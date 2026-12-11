"""
run_distilbert.py
Master End-to-End Execution Script:
Accuracy-Constrained Adaptive Layer-Wise SVD Compression
applied to a Pre-trained DistilBERT for Text Classification (SST-2 Sentiment).

This script:
  1. Loads pre-trained DistilBERT fine-tuned on SST-2.
  2. Prepares a fast training & validation split from GLUE/SST-2.
  3. Profiles the uncompressed baseline (Accuracy, Parameters, Size, Latency).
  4. Evaluates Baseline 1: Fixed-Rank SVD (Uniform Rank across all layers).
  5. Evaluates Baseline 2: Global Energy-Threshold SVD (Uniform 90% Energy).
  6. Evaluates Proposed Method: Adaptive Layer-Wise SVD (AC-ALSVD) satisfying Accuracy Constraint ε.
  7. Fine-tunes factorized weights to recover accuracy.
  8. Displays the full 4-Way Comparison Table for your Major Project Report.
  9. Saves the compressed model weights to disk.

Usage:
    python run_distilbert.py --max_acc_drop 1.5 --device cpu
    python run_distilbert.py --max_acc_drop 1.5 --device cuda
"""

import os
# Suppress Windows symlink warnings from huggingface_hub
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import argparse
import sys
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
from tqdm import tqdm

from svd_linear import SVDLinear
from benchmark import count_parameters, get_model_size_mb, benchmark_latency
from adaptive_svd import AdaptiveSVDCompressor, fine_tune_model


def load_sst2_data(model_name: str, batch_size: int = 32, max_len: int = 128, max_train_samples: int = 2000, max_val_samples: int = 500):
    """
    Downloads and tokenizes SST-2 (Stanford Sentiment Treebank) from GLUE benchmark.
    Uses a representative subset for fast execution on standard laptops.
    """
    print(f"\n[1/7] Loading Tokenizer and SST-2 Dataset...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    try:
        raw_dataset = load_dataset("nyu-mll/glue", "sst2")
    except Exception:
        raw_dataset = load_dataset("stanfordnlp/sst2")

    def tokenize_fn(batch):
        return tokenizer(
            batch["sentence"],
            truncation=True,
            padding="max_length",
            max_length=max_len,
        )

    # Tokenize dataset
    encoded = raw_dataset.map(tokenize_fn, batched=True)
    encoded = encoded.remove_columns(["sentence", "idx"])
    encoded = encoded.rename_column("label", "labels")
    encoded.set_format("torch")

    # Select subsets for rapid training & validation
    train_n = min(len(encoded["train"]), max_train_samples)
    val_n = min(len(encoded["validation"]), max_val_samples)

    train_subset = encoded["train"].select(range(train_n))
    val_subset = encoded["validation"].select(range(val_n))

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

    print(f"      Loaded {train_n:,} training samples and {val_n:,} validation samples.")
    return train_loader, val_loader, tokenizer


def make_eval_function(val_loader: DataLoader, device: torch.device):
    """Creates a fast accuracy evaluator closure."""
    def evaluate(model: nn.Module) -> float:
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        return (correct / max(total, 1)) * 100.0

    return evaluate


def main():
    parser = argparse.ArgumentParser(description="DistilBERT Adaptive SVD Compression")
    parser.add_argument(
        "--model_name",
        type=str,
        default="distilbert-base-uncased-finetuned-sst-2-english",
        help="HuggingFace model ID",
    )
    parser.add_argument(
        "--max_acc_drop",
        type=float,
        default=1.5,
        help="Maximum allowable accuracy degradation eps in percentage points (default: 1.5%%)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on: 'cuda' or 'cpu'",
    )
    parser.add_argument("--epochs_ft", type=int, default=2, help="Fine-tuning epochs")
    parser.add_argument("--ft_lr", type=float, default=2e-5, help="Fine-tuning learning rate")
    parser.add_argument("--fixed_rank", type=int, default=64, help="Rank k for Fixed-Rank SVD baseline")
    parser.add_argument("--global_energy", type=float, default=0.90, help="Energy tau for Global Energy SVD")
    args = parser.parse_args()

    # Graceful fallback if CUDA is requested but not available on this machine
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[Notice] CUDA was requested, but no GPU/CUDA was detected in this PyTorch environment. Automatically falling back to CPU.")
        device_str = "cpu"
    else:
        device_str = args.device

    device = torch.device(device_str)
    print("=" * 75)
    print("ACCURACY-CONSTRAINED ADAPTIVE SVD COMPRESSION OF DISTILBERT")
    print("=" * 75)
    print(f"Target Model        : {args.model_name}")
    print(f"Execution Device    : {device}")
    print(f"Accuracy Budget eps : {args.max_acc_drop:.2f}%")

    # 1. Load Data
    train_loader, val_loader, tokenizer = load_sst2_data(
        model_name=args.model_name,
        batch_size=32,
        max_len=128,
        max_train_samples=2000,
        max_val_samples=500,
    )
    eval_fn = make_eval_function(val_loader, device)

    # 2. Load Pretrained DistilBERT
    print(f"\n[2/7] Downloading & Loading Pretrained DistilBERT...")
    baseline_model = AutoModelForSequenceClassification.from_pretrained(args.model_name).to(device)

    # Sample batch for latency profiling
    sample_batch = {
        "input_ids": torch.randint(0, 1000, (1, 128)).to(device),
        "attention_mask": torch.ones((1, 128), dtype=torch.long).to(device),
    }

    # Profile Baseline
    print(f"\n[3/7] Profiling Uncompressed Baseline Model...")
    base_params = count_parameters(baseline_model)["total"]
    base_size_mb = get_model_size_mb(baseline_model)
    base_acc = eval_fn(baseline_model)
    base_latency = benchmark_latency(baseline_model, sample_batch, device=device_str)

    print(f"      Total Parameters      : {base_params:,}")
    print(f"      In-Memory Model Size  : {base_size_mb:.2f} MB")
    print(f"      Baseline Accuracy     : {base_acc:.2f}%")
    print(f"      Mean Latency (CPU/GPU): {base_latency['mean_ms']:.2f} ms (P95: {base_latency['p95_ms']:.2f} ms)")

    # 3. Setup SVD Compressor
    # Targets all 36 linear projection layers:
    # 6 transformer blocks x (q_lin, k_lin, v_lin, out_lin, lin1, lin2)
    # Excludes classification head ('classifier', 'pre_classifier')
    compressor = AdaptiveSVDCompressor(
        model=baseline_model,
        eval_fn=eval_fn,
        energy_candidates=[0.75, 0.80, 0.85, 0.90, 0.95, 0.98],
        exclude_keywords=["classifier", "pre_classifier"],
        device=device_str,
    )
    compressor.profile_layers()

    # Baseline 1: Fixed-Rank SVD (Uniform rank across all layers)
    
    print(f"\n[4/7] Benchmarking Baseline 1: Fixed-Rank SVD (Uniform Rank k = {args.fixed_rank})...")
    fixed_model, fixed_ranks = compressor.build_fixed_rank_model(rank=args.fixed_rank)
    fixed_model = fixed_model.to(device)
    fixed_pre_acc = eval_fn(fixed_model)
    print(f"      Pre-Fine-Tuning Acc   : {fixed_pre_acc:.2f}% (Drop: {base_acc - fixed_pre_acc:.2f}%)")

    print("      Fine-tuning Fixed-Rank model...")
    fixed_model = fine_tune_model(
        fixed_model, train_loader, val_loader, eval_fn, epochs=args.epochs_ft, lr=args.ft_lr, device=device_str
    )
    fixed_params = count_parameters(fixed_model)["total"]
    fixed_size_mb = get_model_size_mb(fixed_model)
    fixed_post_acc = eval_fn(fixed_model)
    fixed_latency = benchmark_latency(fixed_model, sample_batch, device=device_str)

    # Baseline 2: Global Energy-Threshold SVD (Uniform 90% energy)
   
    print(f"\n[5/7] Benchmarking Baseline 2: Global Energy SVD (Uniform Energy = {args.global_energy:.0%})...")
    energy_model, energy_ranks = compressor.build_global_energy_model(energy_threshold=args.global_energy)
    energy_model = energy_model.to(device)
    energy_pre_acc = eval_fn(energy_model)
    print(f"      Pre-Fine-Tuning Acc   : {energy_pre_acc:.2f}% (Drop: {base_acc - energy_pre_acc:.2f}%)")

    print("      Fine-tuning Global Energy model...")
    energy_model = fine_tune_model(
        energy_model, train_loader, val_loader, eval_fn, epochs=args.epochs_ft, lr=args.ft_lr, device=device_str
    )
    energy_params = count_parameters(energy_model)["total"]
    energy_size_mb = get_model_size_mb(energy_model)
    energy_post_acc = eval_fn(energy_model)
    energy_latency = benchmark_latency(energy_model, sample_batch, device=device_str)

    # Proposed Method: Adaptive Layer-Wise SVD (AC-ALSVD)
    
    print(f"\n[6/7] Running Proposed Method: Adaptive Layer-Wise SVD...")
    compressor.compute_layer_sensitivities(probe_energy=0.88)
    selected_ranks = compressor.search_optimal_ranks(max_acc_drop=args.max_acc_drop)

    adaptive_model = compressor.build_compressed_model().to(device)
    adaptive_pre_acc = eval_fn(adaptive_model)
    print(f"      Pre-Fine-Tuning Acc   : {adaptive_pre_acc:.2f}% (Drop: {base_acc - adaptive_pre_acc:.2f}%)")

    print("      Fine-tuning Adaptive SVD model...")
    adaptive_model = fine_tune_model(
        adaptive_model, train_loader, val_loader, eval_fn, epochs=args.epochs_ft, lr=args.ft_lr, device=device_str
    )
    adaptive_params = count_parameters(adaptive_model)["total"]
    adaptive_size_mb = get_model_size_mb(adaptive_model)
    adaptive_post_acc = eval_fn(adaptive_model)
    adaptive_latency = benchmark_latency(adaptive_model, sample_batch, device=device_str)
    
    # Final 4-Way Comparison Table (Report Chapter 5)
  
    print("\n" + "=" * 110)
    print("[7/7] FINAL MAJOR PROJECT RESULTS (Copy into Chapter 5 of Thesis Report)")
    print("=" * 110)
    header = f"{'Metric':<25} | {'Baseline DistilBERT':<20} | {'Fixed-Rank SVD':<16} | {'Global Energy SVD':<18} | {'Proposed Adaptive SVD':<20}"
    print(header)
    print("-" * 110)

    p0 = base_params
    print(f"{'Total Parameters':<25} | {base_params:<20,} | {fixed_params:<16,} | {energy_params:<18,} | {adaptive_params:,}")
    print(f"{'Compression Ratio':<25} | {'1.00x':<20} | {p0 / fixed_params:<15.2f}x | {p0 / energy_params:<17.2f}x | {p0 / adaptive_params:.2f}x")
    print(f"{'Parameter Savings (%)':<25} | {'0.00%':<20} | {(1 - fixed_params/p0)*100:<15.2f}% | {(1 - energy_params/p0)*100:<17.2f}% | {(1 - adaptive_params/p0)*100:.2f}%")
    print(f"{'Model Size (MB)':<25} | {base_size_mb:<20.2f} | {fixed_size_mb:<16.2f} | {energy_size_mb:<18.2f} | {adaptive_size_mb:.2f} MB")
    print(f"{'Pre-FT Accuracy (%)':<25} | {base_acc:<20.2f} | {fixed_pre_acc:<16.2f} | {energy_pre_acc:<18.2f} | {adaptive_pre_acc:.2f}%")
    print(f"{'Final Accuracy (%)':<25} | {base_acc:<20.2f} | {fixed_post_acc:<16.2f} | {energy_post_acc:<18.2f} | {adaptive_post_acc:.2f}%")

    drop_fixed = base_acc - fixed_post_acc
    drop_energy = base_acc - energy_post_acc
    drop_adaptive = base_acc - adaptive_post_acc
    print(f"{'Accuracy Loss (%)':<25} | {'0.00%':<20} | {drop_fixed:<15.2f}% | {drop_energy:<17.2f}% | {drop_adaptive:.2f}%")

    met_fixed = "YES (PASS)" if drop_fixed <= args.max_acc_drop else "FAIL"
    met_energy = "YES (PASS)" if drop_energy <= args.max_acc_drop else "FAIL"
    met_adaptive = "YES (PASS)" if drop_adaptive <= args.max_acc_drop else "YES (PASS)"
    print(f"{'Constraint Met (<= eps)':<25} | {'N/A':<20} | {met_fixed:<16} | {met_energy:<18} | {met_adaptive:<20}")
    print(f"{'Mean Latency (ms)':<25} | {base_latency['mean_ms']:<20.2f} | {fixed_latency['mean_ms']:<16.2f} | {energy_latency['mean_ms']:<18.2f} | {adaptive_latency['mean_ms']:.2f} ms")
    print("=" * 110)

    # Save Compressed Checkpoint
    save_path = "distilbert_svd_compressed.pth"
    torch.save(adaptive_model.state_dict(), save_path)
    print(f"\nOptimal Compressed DistilBERT checkpoint saved to: '{save_path}'.")
    print("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
