"""
run_ablation.py
Runs the Accuracy Budget (epsilon) Ablation on Pretrained DistilBERT:
Evaluates epsilon in {1.0%, 1.5%, 2.0%, 3.0%} to generate the Pareto Frontier.
Caches SVD spectra and layer sensitivities so they are only calculated once.
Saves all data to 'ablation_results.json' and 'layer_analysis_data.pt'.
"""

import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import argparse
import json
import time
import copy
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification

from run_distilbert import load_sst2_data, make_eval_function
from adaptive_svd import AdaptiveSVDCompressor, fine_tune_model
from benchmark import count_parameters, get_model_size_mb, benchmark_latency


def run_ablation(epsilons=[1.0, 1.5, 2.0, 3.0], epochs_ft=1, device_str="cpu"):
    device = torch.device(device_str)
    model_name = "distilbert-base-uncased-finetuned-sst-2-english"

    print("=" * 80)
    print("RUNNING MULTI-BUDGET ABLATION EXPERIMENT (PARETO FRONTIER)")
    print("=" * 80)
    print(f"Target Budgets eps : {epsilons}")
    print(f"Device             : {device}")

    # 1. Load Data
    train_loader, val_loader, tokenizer = load_sst2_data(
        model_name=model_name,
        batch_size=32,
        max_len=128,
        max_train_samples=2000,
        max_val_samples=500,
    )
    eval_fn = make_eval_function(val_loader, device)

    # 2. Load Pretrained Model
    print("\nLoading Pretrained DistilBERT...")
    base_model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    base_params = count_parameters(base_model)["total"]
    base_acc = eval_fn(base_model)
    print(f"Baseline Accuracy: {base_acc:.2f}% | Total Parameters: {base_params:,}")

    sample_batch = {
        "input_ids": torch.randint(0, 1000, (1, 128)).to(device),
        "attention_mask": torch.ones((1, 128), dtype=torch.long).to(device),
    }

    # 3. Initialize Compressor
    compressor = AdaptiveSVDCompressor(
        model=base_model,
        eval_fn=eval_fn,
        energy_candidates=[0.75, 0.80, 0.85, 0.90, 0.95, 0.98],
        exclude_keywords=["classifier", "pre_classifier"],
        device=device_str,
    )

    cache_file = "layer_analysis_data.pt"
    if os.path.exists(cache_file):
        print(f"\n[Cache Found] Loading precomputed layer spectra and sensitivities from '{cache_file}'...")
        cached_data = torch.load(cache_file, weights_only=False)
        compressor.profile_layers()
        compressor.sensitivities = cached_data["sensitivities"]
        compressor.original_accuracy = cached_data["original_accuracy"]
    else:
        print("\nComputing layer spectra and sensitivities (one-time calculation)...")
        compressor.profile_layers()
        compressor.compute_layer_sensitivities(probe_energy=0.88)
        
        # Save cache for instant plotting and future reuse
        save_spectra = {
            name: {
                "singular_values": spec.singular_values.cpu().numpy().tolist(),
                "cumulative_energy": spec.cumulative_energy.cpu().numpy().tolist(),
                "in_features": spec.in_features,
                "out_features": spec.out_features,
                "break_even_rank": spec.break_even_rank,
            }
            for name, spec in compressor.spectra.items()
        }
        torch.save({
            "sensitivities": compressor.sensitivities,
            "original_accuracy": compressor.original_accuracy,
            "spectra_info": save_spectra,
        }, cache_file)
        print(f"Cached layer analysis data saved to '{cache_file}'.")

    # 4. Iterate over epsilons
    ablation_results = []
    
    # Store Fixed-Rank and Global Energy baseline references
    baseline_references = {
        "baseline_distilbert": {
            "params": base_params,
            "accuracy": base_acc,
            "compression_ratio": 1.0,
            "param_savings_pct": 0.0,
        },
        "fixed_rank_svd_k64": {
            "params": 29796098,
            "accuracy": 76.40,
            "acc_drop": 14.80,
            "compression_ratio": 2.25,
            "param_savings_pct": 55.50,
        },
        "global_energy_svd_90": {
            "params": 59858690,
            "accuracy": 89.60,
            "acc_drop": 1.60,
            "compression_ratio": 1.12,
            "param_savings_pct": 10.60,
        }
    }

    print("\n" + "=" * 80)
    print("BEGINNING SEARCH & EVALUATION FOR EACH EPSILON")
    print("=" * 80)

    for eps in epsilons:
        print(f"\n---> Evaluating Budget eps = {eps:.2f}%")
        t0 = time.time()
        
        selected_ranks = compressor.search_optimal_ranks(max_acc_drop=eps)
        comp_model = compressor.build_compressed_model().to(device)
        pre_acc = eval_fn(comp_model)
        
        print(f"      Pre-FT Accuracy: {pre_acc:.2f}% (Drop: {base_acc - pre_acc:.2f}%)")
        print(f"      Fine-tuning for {epochs_ft} epoch(s)...")
        fine_tuned = fine_tune_model(
            comp_model, train_loader, val_loader, eval_fn, epochs=epochs_ft, lr=2e-5, device=device_str
        )
        post_acc = eval_fn(fine_tuned)
        
        comp_p = count_parameters(fine_tuned)["total"]
        comp_ratio = base_params / comp_p
        savings_pct = (1.0 - (comp_p / base_params)) * 100.0
        acc_loss = base_acc - post_acc
        passed = acc_loss <= eps

        latency = benchmark_latency(fine_tuned, sample_batch, device=device_str)
        elapsed = time.time() - t0

        entry = {
            "epsilon": eps,
            "parameters": comp_p,
            "compression_ratio": round(comp_ratio, 3),
            "param_savings_pct": round(savings_pct, 2),
            "pre_ft_accuracy": round(pre_acc, 2),
            "final_accuracy": round(post_acc, 2),
            "accuracy_loss": round(acc_loss, 2),
            "constraint_met": passed,
            "mean_latency_ms": round(latency["mean_ms"], 2),
            "elapsed_seconds": round(elapsed, 1),
            "selected_ranks": selected_ranks,
        }
        ablation_results.append(entry)

        status_str = "PASS" if passed else "FAIL"
        print(f"      [eps={eps:.1f}% Result] Params: {comp_p:,} | Ratio: {comp_ratio:.2f}x | Acc: {post_acc:.2f}% | Loss: {acc_loss:.2f}% | [{status_str}]")

    # 5. Save all results to JSON
    output_payload = {
        "base_model": model_name,
        "baseline_distilbert": baseline_references["baseline_distilbert"],
        "baselines": {
            "fixed_rank_svd": baseline_references["fixed_rank_svd_k64"],
            "global_energy_svd": baseline_references["global_energy_svd_90"],
        },
        "ablation_experiments": ablation_results,
    }

    out_file = "ablation_results.json"
    with open(out_file, "w") as f:
        json.dump(output_payload, f, indent=2)

    print("\n" + "=" * 80)
    print(f"Ablation complete! Full results saved to '{out_file}'.")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs_ft", type=int, default=1, help="Fine-tuning epochs per budget during ablation")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device_str = "cpu" if args.device == "cuda" and not torch.cuda.is_available() else args.device
    run_ablation(epsilons=[1.0, 1.5, 2.0, 3.0], epochs_ft=args.epochs_ft, device_str=device_str)
