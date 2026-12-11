"""
main.py
End-to-end execution script for Accuracy-Constrained Adaptive Layer-Wise SVD Compression of Transformer models.

Usage:
    python main.py --max_acc_drop 1.5 --device cpu
    python main.py --model distilbert --dataset sst2 --max_acc_drop 1.0
"""

import argparse
import sys
from typing import Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

from models import TransformerClassifier
from svd_linear import SVDLinear
from adaptive_svd import (
    AdaptiveSVDCompressor,
    fine_tune_model,
    find_compressible_linear_layers,
    replace_submodule,
)
from benchmark import count_parameters, get_model_size_mb, benchmark_latency


def create_synthetic_data(
    num_samples: int = 1200,
    seq_len: int = 64,
    vocab_size: int = 2000,
    num_classes: int = 2,
    batch_size: int = 32,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Creates synthetic tokenized text classification data for reproducible testing.
    Can be seamlessly swapped with HuggingFace SST-2 / GLUE dataset.
    """
    torch.manual_seed(42)
    X = torch.randint(0, vocab_size, (num_samples, seq_len))
    # Synthetic labels correlated with presence of specific token clusters
    y = ((X[:, :8].sum(dim=1) % num_classes) == 1).long()

    # Split: 60% Train, 20% Val, 20% Test
    n_train = int(0.6 * num_samples)
    n_val = int(0.2 * num_samples)

    train_ds = TensorDataset(X[:n_train], y[:n_train])
    val_ds = TensorDataset(X[n_train:n_train + n_val], y[n_train:n_train + n_val])
    test_ds = TensorDataset(X[n_train + n_val:], y[n_train + n_val:])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def make_evaluator(dataloader: DataLoader, device: torch.device):
    """Creates a fast accuracy evaluation closure."""
    def evaluate(model: nn.Module) -> float:
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, (tuple, list)):
                    x, y = batch[0].to(device), batch[1].to(device)
                    logits = model(x)
                elif isinstance(batch, dict):
                    input_ids = batch["input_ids"].to(device)
                    attn = batch.get("attention_mask", None)
                    if attn is not None:
                        attn = attn.to(device)
                    y = batch["labels"].to(device)
                    out = model(input_ids=input_ids, attention_mask=attn)
                    logits = out.logits if hasattr(out, "logits") else out
                else:
                    continue

                preds = torch.argmax(logits, dim=-1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        return (correct / max(total, 1)) * 100.0

    return evaluate


def main():
    parser = argparse.ArgumentParser(description="Adaptive Layer-Wise SVD Compression")
    parser.add_argument("--max_acc_drop", type=float, default=1.5, help="User accuracy constraint ε (%%)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs_ft", type=int, default=3, help="Fine-tuning epochs post-compression")
    parser.add_argument("--ft_lr", type=float, default=3e-4, help="Fine-tuning learning rate")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Executing on device: {device}")
    print(f"Accuracy Constraint ε: {args.max_acc_drop:.2f}%")

    # 1. Prepare Dataset
    print("\nPreparing benchmark dataset...")
    train_loader, val_loader, test_loader = create_synthetic_data(
        num_samples=1600, seq_len=64, vocab_size=2000, num_classes=2, batch_size=32
    )
    val_eval_fn = make_evaluator(val_loader, device)
    test_eval_fn = make_evaluator(test_loader, device)

    # 2. Instantiate Baseline Transformer Model
    # 4 layers x (4 Attention projections + 2 FFN projections) = 24 compressible linear matrices!
    print("Initializing Transformer model...")
    baseline_model = TransformerClassifier(
        vocab_size=2000,
        embed_dim=256,
        num_heads=4,
        ffn_dim=512,
        num_layers=4,
        num_classes=2,
        max_seq_len=64,
    ).to(device)

    # Quick pre-training so the weights contain real learned singular value decay
    print("Pre-training baseline model for 3 epochs to establish weights...")
    baseline_model = fine_tune_model(
        baseline_model, train_loader, val_loader, val_eval_fn, epochs=3, lr=1e-3, device=args.device
    )

    sample_x = torch.randint(0, 2000, (1, 64)).to(device)

    # Baseline Benchmarking
    base_params = count_parameters(baseline_model)["total"]
    base_size_mb = get_model_size_mb(baseline_model)
    base_val_acc = val_eval_fn(baseline_model)
    base_test_acc = test_eval_fn(baseline_model)
    base_latency = benchmark_latency(baseline_model, sample_x, device=args.device)

    print("\n" + "=" * 70)
    print("BASELINE MODEL PROFILE")
    print("=" * 70)
    print(f"Total Parameters      : {base_params:,}")
    print(f"Model In-Memory Size  : {base_size_mb:.2f} MB")
    print(f"Validation Accuracy   : {base_val_acc:.2f}%")
    print(f"Test Accuracy         : {base_test_acc:.2f}%")
    print(f"CPU/GPU Mean Latency  : {base_latency['mean_ms']:.2f} ms (P95: {base_latency['p95_ms']:.2f} ms)")

    # 3. Initialize Adaptive SVD Compressor
    compressor = AdaptiveSVDCompressor(
        model=baseline_model,
        eval_fn=val_eval_fn,
        energy_candidates=[0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
        exclude_keywords=["classifier"],
        device=args.device,
    )
    compressor.profile_layers()

    # Baseline Method 1: Fixed-Rank SVD (Uniform Rank k = 64)
   
    print("\n" + "=" * 70)
    print("EVALUATING BASELINE 1: Fixed-Rank SVD (Rank k = 64)")
    print("=" * 70)
    fixed_model, fixed_ranks = compressor.build_fixed_rank_model(rank=64)
    fixed_model = fixed_model.to(device)
    fixed_pre_acc = test_eval_fn(fixed_model)
    print(f"Fixed-Rank SVD Pre-Fine-Tuning Test Acc: {fixed_pre_acc:.2f}%")
    fixed_model = fine_tune_model(
        fixed_model, train_loader, val_loader, val_eval_fn, epochs=args.epochs_ft, lr=args.ft_lr, device=args.device
    )
    fixed_params = count_parameters(fixed_model)["total"]
    fixed_size_mb = get_model_size_mb(fixed_model)
    fixed_test_acc = test_eval_fn(fixed_model)
    fixed_latency = benchmark_latency(fixed_model, sample_x, device=args.device)

    # Baseline Method 2: Global Energy-Threshold SVD (Uniform tau = 90%)
  
    print("\n" + "=" * 70)
    print("EVALUATING BASELINE 2: Global Energy SVD (Uniform Energy = 90%)")
    print("=" * 70)
    energy_model, energy_ranks = compressor.build_global_energy_model(energy_threshold=0.90)
    energy_model = energy_model.to(device)
    energy_pre_acc = test_eval_fn(energy_model)
    print(f"Global Energy SVD Pre-Fine-Tuning Test Acc: {energy_pre_acc:.2f}%")
    energy_model = fine_tune_model(
        energy_model, train_loader, val_loader, val_eval_fn, epochs=args.epochs_ft, lr=args.ft_lr, device=args.device
    )
    energy_params = count_parameters(energy_model)["total"]
    energy_size_mb = get_model_size_mb(energy_model)
    energy_test_acc = test_eval_fn(energy_model)
    energy_latency = benchmark_latency(energy_model, sample_x, device=args.device)

   
    # Proposed Method: Adaptive Layer-Wise SVD (AC-ALSVD)
    
    print("\n" + "=" * 70)
    print("EVALUATING PROPOSED METHOD: Adaptive Layer-Wise SVD (AC-ALSVD)")
    print("=" * 70)
    compressor.compute_layer_sensitivities(probe_energy=0.85)
    selected_ranks = compressor.search_optimal_ranks(max_acc_drop=args.max_acc_drop)

    compressed_model = compressor.build_compressed_model().to(device)
    pre_ft_test_acc = test_eval_fn(compressed_model)
    print(f"Adaptive SVD Pre-Fine-Tuning Test Acc: {pre_ft_test_acc:.2f}%")

    fine_tuned_model = fine_tune_model(
        compressed_model,
        train_loader,
        val_loader,
        val_eval_fn,
        epochs=args.epochs_ft,
        lr=args.ft_lr,
        device=args.device,
    )

    comp_params = count_parameters(fine_tuned_model)["total"]
    comp_size_mb = get_model_size_mb(fine_tuned_model)
    comp_test_acc = test_eval_fn(fine_tuned_model)
    comp_latency = benchmark_latency(fine_tuned_model, sample_x, device=args.device)

    # Comprehensive 4-Way Comparison Table (For Thesis Chapter 5)

    print("\n" + "=" * 110)
    print("FINAL EXPERIMENTAL RESULTS COMPARISON (For Thesis Chapter 5)")
    print("=" * 110)
    header = f"{'Metric':<25} | {'Baseline (FP32)':<16} | {'Fixed-Rank SVD':<16} | {'Global Energy SVD':<18} | {'Proposed Adaptive SVD':<20}"
    print(header)
    print("-" * 110)

    p_orig = base_params
    print(f"{'Total Parameters':<25} | {base_params:<16,} | {fixed_params:<16,} | {energy_params:<18,} | {comp_params:,}")
    print(f"{'Compression Ratio':<25} | {'1.00x':<16} | {p_orig / fixed_params:<15.2f}x | {p_orig / energy_params:<17.2f}x | {p_orig / comp_params:.2f}x")
    print(f"{'Parameter Savings (%)':<25} | {'0.00%':<16} | {(1 - fixed_params/p_orig)*100:<15.2f}% | {(1 - energy_params/p_orig)*100:<17.2f}% | {(1 - comp_params/p_orig)*100:.2f}%")
    print(f"{'Model Size (MB)':<25} | {base_size_mb:<16.2f} | {fixed_size_mb:<16.2f} | {energy_size_mb:<18.2f} | {comp_size_mb:.2f} MB")
    print(f"{'Pre-FT Test Acc (%)':<25} | {base_test_acc:<16.2f} | {fixed_pre_acc:<16.2f} | {energy_pre_acc:<18.2f} | {pre_ft_test_acc:.2f}%")
    print(f"{'Final Test Acc (%)':<25} | {base_test_acc:<16.2f} | {fixed_test_acc:<16.2f} | {energy_test_acc:<18.2f} | {comp_test_acc:.2f}%")
    
    diff_fixed = base_test_acc - fixed_test_acc
    diff_energy = base_test_acc - energy_test_acc
    diff_prop = base_test_acc - comp_test_acc
    print(f"{'Accuracy Drop (%)':<25} | {'0.00%':<16} | {diff_fixed:<15.2f}% | {diff_energy:<17.2f}% | {diff_prop:.2f}%")
    
    stat_prop = "YES (PASS)" if diff_prop <= args.max_acc_drop else "FAIL"
    stat_fixed = "YES (PASS)" if diff_fixed <= args.max_acc_drop else "FAIL"
    stat_energy = "YES (PASS)" if diff_energy <= args.max_acc_drop else "FAIL"
    print(f"{'Constraint Met (≤ ε)':<25} | {'N/A':<16} | {stat_fixed:<16} | {stat_energy:<18} | {stat_prop:<20}")
    print(f"{'Mean Latency (ms)':<25} | {base_latency['mean_ms']:<16.2f} | {fixed_latency['mean_ms']:<16.2f} | {energy_latency['mean_ms']:<18.2f} | {comp_latency['mean_ms']:.2f} ms")
    print("=" * 110)

    # Save Checkpoint
    checkpoint_path = "adaptive_svd_transformer_best.pth"
    torch.save(fine_tuned_model.state_dict(), checkpoint_path)
    print(f"\nFinal compressed model weights saved to '{checkpoint_path}'.")


if __name__ == "__main__":
    main()
