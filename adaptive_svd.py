#Core implementation of the Accuracy-Constrained Adaptive Layer-Wise SVD Compression algorithm for Transformer architectures.



import copy
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Callable
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from svd_linear import SVDLinear


@dataclass
class LayerSpectrum:
    #Stores the singular value decomposition and energy metrics of a layer.
    layer_name: str
    in_features: int
    out_features: int
    singular_values: torch.Tensor          # 1D tensor of singular values (descending)
    cumulative_energy: torch.Tensor        # Cumulative squared singular value ratios
    break_even_rank: int                   # floor((m * n) / (m + n))
    U: torch.Tensor
    S: torch.Tensor
    Vh: torch.Tensor

    def get_rank_for_energy(self, energy_threshold: float) -> int:
        #Returns the smallest rank k such that cumulative energy >= energy_threshold bounded by [1, break_even_rank - 1].
        
        # Find index where cumulative energy exceeds threshold
        indices = torch.where(self.cumulative_energy >= energy_threshold)[0]
        if len(indices) == 0:
            k = len(self.singular_values)
        else:
            k = int(indices[0].item()) + 1

        # Must save parameters, so rank cannot exceed break_even_rank - 1
        k_capped = max(1, min(k, self.break_even_rank - 1))
        return k_capped


def find_compressible_linear_layers(
    model: nn.Module,
    exclude_keywords: Optional[List[str]] = None
) -> Dict[str, nn.Linear]:
    
    #Recursively finds all nn.Linear layers in the model, excluding classifier heads  or embedding projections if specified
    
    
    if exclude_keywords is None:
        exclude_keywords = ["classifier", "head", "pooler", "lm_head"]

    compressible = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Check if any excluded keyword is in the module name
            if not any(kw in name.lower() for kw in exclude_keywords):
                compressible[name] = module
    return compressible


def replace_submodule(model: nn.Module, target_name: str, new_module: nn.Module):
    
    #Replaces a nested submodule in a PyTorch model in-place given its dot-separated name.
    
    names = target_name.split(".")
    curr = model
    for name in names[:-1]:
        curr = getattr(curr, name)
    setattr(curr, names[-1], new_module)


class AdaptiveSVDCompressor:

    #Orchestrates the accuracy-constrained adaptive SVD compression pipeline.
    

    def __init__(
        self,
        model: nn.Module,
        eval_fn: Callable[[nn.Module], float],
        energy_candidates: Optional[List[float]] = None,
        exclude_keywords: Optional[List[str]] = None,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.eval_fn = eval_fn
        self.energy_candidates = energy_candidates or [0.75, 0.80, 0.85, 0.90, 0.95, 0.98]
        self.exclude_keywords = exclude_keywords or ["classifier", "head", "pooler"]

        self.spectra: Dict[str, LayerSpectrum] = {}
        self.sensitivities: Dict[str, float] = {}
        self.selected_ranks: Dict[str, int] = {}
        self.original_accuracy: float = 0.0

    def profile_layers(self):
        
        #Step 1: Compute SVD and energy spectra for all compressible linear layers.
        
        print("\n" + "=" * 60)
        print("STEP 1: Profiling Layer Singular Value Spectra")
        print("=" * 60)

        compressible_layers = find_compressible_linear_layers(
            self.model, self.exclude_keywords
        )
        print(f"Found {len(compressible_layers)} compressible linear layers.")

        for name, layer in compressible_layers.items():
            W = layer.weight.data.clone().to(dtype=torch.float32, device="cpu")
            m, n = layer.out_features, layer.in_features
            break_even = (m * n) // (m + n)

            # Compute SVD: W = U @ diag(S) @ Vh
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)

            # Cumulative energy: sum_{i=1}^k (sigma_i)^2 / sum_{all} (sigma_i)^2
            squared_s = S ** 2
            total_energy = torch.sum(squared_s)
            cumulative_energy = torch.cumsum(squared_s, dim=0) / total_energy

            self.spectra[name] = LayerSpectrum(
                layer_name=name,
                in_features=n,
                out_features=m,
                singular_values=S,
                cumulative_energy=cumulative_energy,
                break_even_rank=break_even,
                U=U,
                S=S,
                Vh=Vh,
            )

        print(f"Successfully computed SVD spectra for all {len(self.spectra)} layers.")

    def compute_layer_sensitivities(self, probe_energy: float = 0.90):
        
        #Step 2: Measure layer-wise accuracy sensitivity S_l = Delta Acc / Delta Params.
        #Evaluates one layer truncated at probe_energy while keeping all others original.
        
        print("\n" + "=" * 60)
        print(f"STEP 2: Computing Layer Sensitivities (Probe Energy = {probe_energy:.0%})")
        print("=" * 60)

        # Baseline accuracy
        self.original_accuracy = self.eval_fn(self.model)
        print(f"Original Baseline Model Accuracy: {self.original_accuracy:.2f}%")

        for name, spec in tqdm(self.spectra.items(), desc="Sensitivity Analysis"):
            # Rank at probe energy
            rank_k = spec.get_rank_for_energy(probe_energy)
            orig_layer = dict(self.model.named_modules())[name]

            # Construct temporary SVD layer
            svd_layer = SVDLinear.from_linear(
                orig_layer, rank=rank_k, U=spec.U, S=spec.S, Vh=spec.Vh
            ).to(self.device)

            # Swap layer in model temporarily
            replace_submodule(self.model, name, svd_layer)

            # Evaluate accuracy drop
            perturbed_acc = self.eval_fn(self.model)
            acc_drop = max(0.0, self.original_accuracy - perturbed_acc)

            # Parameter savings
            orig_p = spec.in_features * spec.out_features
            comp_p = rank_k * (spec.in_features + spec.out_features)
            param_saved = orig_p - comp_p

            # Sensitivity score: accuracy drop per million parameters saved
            sensitivity = (acc_drop / max(param_saved, 1)) * 1e6
            self.sensitivities[name] = sensitivity

            # Revert back to original linear layer
            replace_submodule(self.model, name, orig_layer)

        print("\nTop 3 Most Sensitive Layers (Require higher ranks):")
        sorted_by_sens = sorted(self.sensitivities.items(), key=lambda x: x[1], reverse=True)
        for name, s in sorted_by_sens[:3]:
            print(f"  - {name}: Sensitivity = {s:.4f}")

        print("Top 3 Least Sensitive Layers (Tolerate aggressive compression):")
        for name, s in sorted_by_sens[-3:]:
            print(f"  - {name}: Sensitivity = {s:.4f}")

    def search_optimal_ranks(self, max_acc_drop: float = 1.0) -> Dict[str, int]:
        """
        Step 3: Adaptive accuracy-constrained rank search algorithm.
        Allocates higher ranks to sensitive layers and lower ranks to robust layers,
        iteratively satisfying: (Acc_orig - Acc_compressed) <= max_acc_drop.
        """
        print("\n" + "=" * 60)
        print(f"STEP 3: Searching Optimal Ranks (Max Accuracy Drop eps = {max_acc_drop:.2f}%)")
        print("=" * 60)

        # Sort layers by sensitivity
        sorted_layers = sorted(self.sensitivities.items(), key=lambda x: x[1], reverse=True)
        sens_values = [s for _, s in sorted_layers]
        q75 = float(torch.quantile(torch.tensor(sens_values), 0.75))
        q25 = float(torch.quantile(torch.tensor(sens_values), 0.25))

        # Initial rank allocation based on quartiles:
        # High sensitivity (> q75) -> 98% energy
        # Moderate sensitivity -> 92% energy
        # Low sensitivity (< q25) -> 82% energy
        ranks = {}
        for name, s in self.sensitivities.items():
            spec = self.spectra[name]
            if s >= q75:
                energy = 0.98
            elif s <= q25:
                energy = 0.82
            else:
                energy = 0.92
            ranks[name] = spec.get_rank_for_energy(energy)

        # Temporarily apply initial ranks to evaluate joint accuracy
        orig_modules = {}
        for name, r in ranks.items():
            orig_layer = dict(self.model.named_modules())[name]
            orig_modules[name] = orig_layer
            spec = self.spectra[name]
            svd_layer = SVDLinear.from_linear(
                orig_layer, rank=r, U=spec.U, S=spec.S, Vh=spec.Vh
            ).to(self.device)
            replace_submodule(self.model, name, svd_layer)

        curr_acc = self.eval_fn(self.model)
        drop = self.original_accuracy - curr_acc
        print(f"Initial Multi-Layer Compressed Accuracy: {curr_acc:.2f}% (Drop: {drop:.2f}%)")

        # Iterative refinement: if accuracy loss exceeds limit, boost rank of the most sensitive layer
        iteration = 0
        max_iterations = len(ranks) * 3

        while drop > max_acc_drop and iteration < max_iterations:
            iteration += 1
            # Find the most sensitive layer whose rank is still below its break-even limit
            boost_layer = None
            for name, _ in sorted_layers:
                spec = self.spectra[name]
                if ranks[name] < (spec.break_even_rank - 1):
                    boost_layer = name
                    break

            if boost_layer is None:
                print("All layers reached maximum break-even rank. Cannot boost further.")
                break

            # Increase rank by 10% toward break-even
            spec = self.spectra[boost_layer]
            step = max(2, (spec.break_even_rank - ranks[boost_layer]) // 4)
            ranks[boost_layer] = min(spec.break_even_rank - 1, ranks[boost_layer] + step)

            # Update layer in model
            svd_layer = SVDLinear.from_linear(
                orig_modules[boost_layer],
                rank=ranks[boost_layer],
                U=spec.U,
                S=spec.S,
                Vh=spec.Vh,
            ).to(self.device)
            replace_submodule(self.model, boost_layer, svd_layer)

            curr_acc = self.eval_fn(self.model)
            drop = self.original_accuracy - curr_acc
            print(f"  [Iter {iteration:02d}] Boosted '{boost_layer}' -> Rank {ranks[boost_layer]} | Acc: {curr_acc:.2f}% (Drop: {drop:.2f}%)")

        # Revert model to original state before permanent replacement
        for name, orig_layer in orig_modules.items():
            replace_submodule(self.model, name, orig_layer)

        self.selected_ranks = ranks
        print(f"\nCompleted rank selection in {iteration} refinement steps.")
        return ranks

    def build_fixed_rank_model(self, rank: int) -> Tuple[nn.Module, Dict[str, int]]:
        
        #Baseline Method 1: Fixed-Rank SVD, Assigns the same rank k to all compressible layers (capped by break-even).
        
        fixed_ranks = {}
        for name, spec in self.spectra.items():
            fixed_ranks[name] = max(1, min(rank, spec.break_even_rank - 1))
        
        comp_model = self._build_model_from_ranks(fixed_ranks)
        return comp_model, fixed_ranks

    def build_global_energy_model(self, energy_threshold: float = 0.90) -> Tuple[nn.Module, Dict[str, int]]:
        """
        Baseline Method 2: Global Energy-Threshold SVD.
        Assigns a uniform energy retention threshold (e.g. 90%) across all layers,
        ignoring layer sensitivity differences.
        """
        energy_ranks = {}
        for name, spec in self.spectra.items():
            energy_ranks[name] = spec.get_rank_for_energy(energy_threshold)
        
        comp_model = self._build_model_from_ranks(energy_ranks)
        return comp_model, energy_ranks

    def _build_model_from_ranks(self, ranks: Dict[str, int]) -> nn.Module:
        """Internal helper to construct an SVD-factorized model from a rank dictionary."""
        compressed_model = copy.deepcopy(self.model)
        for name, rank in ranks.items():
            spec = self.spectra[name]
            orig_layer = dict(compressed_model.named_modules())[name]
            svd_layer = SVDLinear.from_linear(
                orig_layer, rank=rank, U=spec.U, S=spec.S, Vh=spec.Vh
            ).to(self.device)
            replace_submodule(compressed_model, name, svd_layer)
        return compressed_model

    def build_compressed_model(self) -> nn.Module:
        
        # Step 4: Permanently replaces target layers with SVDLinear modules using chosen adaptive ranks.
        print("\n" + "=" * 60)
        print("STEP 4: Constructing Factorized Adaptive SVD Model")
        print("=" * 60)
        return self._build_model_from_ranks(self.selected_ranks)


def fine_tune_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    eval_fn: Callable[[nn.Module], float],
    epochs: int = 3,
    lr: float = 2e-5,
    device: str = "cpu",
) -> nn.Module:
    """
    Step 5: Post-compression fine-tuning to recover lost accuracy.
    Uses AdamW optimizer with weight decay.
    """
    print("\n" + "=" * 60)
    print(f"STEP 5: Fine-Tuning Compressed Model ({epochs} Epochs, LR={lr})")
    print("=" * 60)

    dev = torch.device(device)
    model.to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    best_acc = eval_fn(model)
    best_weights = copy.deepcopy(model.state_dict())
    print(f"Initial Pre-Fine-Tuning Accuracy: {best_acc:.2f}%")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        batches = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            optimizer.zero_grad()
            if isinstance(batch, dict):
                input_ids = batch["input_ids"].to(dev)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(dev)
                labels = batch["labels"].to(dev)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
            elif isinstance(batch, (tuple, list)):
                x, labels = batch[0].to(dev), batch[1].to(dev)
                logits = model(x)
            else:
                continue

            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            batches += 1

        val_acc = eval_fn(model)
        avg_loss = total_loss / max(batches, 1)
        print(f"Epoch {epoch}: Train Loss = {avg_loss:.4f} | Validation Acc = {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    print(f"Fine-tuning complete. Best Recovered Accuracy: {best_acc:.2f}%")
    return model
