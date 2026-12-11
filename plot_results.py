"""
plot_results.py
Generates 3 charts:
  1. 'pareto_tradeoff_curve.png'       : Compression Ratio vs. Accuracy Budget (eps)
  2. 'singular_value_spectra.png'      : SVD decay curves (Attention vs. FFN layers)
  3. 'layer_sensitivity_barchart.png'  : Layer-wise sensitivity ranking across all 36 layers
"""

import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

# Set publication style
plt.rcParams.update({
    "font.size": 11,
    "font.family": "sans-serif",
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
})


def plot_pareto_curve(json_path="ablation_results.json", output_path="pareto_tradeoff_curve.png"):
    
    #Graph 1: Pareto-Optimal Trade-off Curve (Compression vs. Accuracy Loss)
    
    if not os.path.exists(json_path):
        print(f"Warning: '{json_path}' not found. Cannot plot Pareto curve.")
        return

    with open(json_path, "r") as f:
        data = json.load(f)

    experiments = data["ablation_experiments"]
    fixed_ref = data["baselines"]["fixed_rank_svd"]
    energy_ref = data["baselines"]["global_energy_svd"]

    epsilons = [e["epsilon"] for e in experiments]
    ratios = [e["compression_ratio"] for e in experiments]
    acc_losses = [e["accuracy_loss"] for e in experiments]
    savings = [e["param_savings_pct"] for e in experiments]

    fig, ax1 = plt.subplots(figsize=(8, 5.5))

    # Plot Adaptive SVD curve
    ax1.plot(epsilons, ratios, marker="o", color="#1f77b4", linewidth=2.5, markersize=8, label="Proposed Adaptive SVD (AC-ALSVD)")
    for x, y, loss in zip(epsilons, ratios, acc_losses):
        ax1.annotate(f"{y:.2f}x\n(loss: {loss:.1f}%)", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, fontweight="bold", color="#1f77b4")

    # Plot Baseline References
    ax1.scatter([14.80], [fixed_ref["compression_ratio"]], color="#d62728", s=130, marker="X", zorder=5, label=f"Fixed-Rank SVD (k=64, Loss={fixed_ref['acc_drop']:.1f}%)")
    ax1.scatter([energy_ref["acc_drop"]], [energy_ref["compression_ratio"]], color="#ff7f0e", s=130, marker="s", zorder=5, label=f"Global Energy SVD (90%, Loss={energy_ref['acc_drop']:.1f}%)")

    ax1.set_xlabel("Accuracy Degradation Budget ε (%)", fontweight="bold")
    ax1.set_ylabel("Parameter Compression Ratio (X)", color="#1f77b4", fontweight="bold")
    ax1.set_title("Pareto-Optimal Trade-Off: Compression Ratio vs. Accuracy Budget (ε)", pad=14, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.set_xlim(0.5, 4.0)
    ax1.set_ylim(1.0, max(ratios) * 1.3)

    # Secondary axis: Parameter Savings (%)
    ax2 = ax1.twinx()
    ax2.plot(epsilons, savings, linestyle=":", color="#2ca02c", alpha=0.7, label="Parameter Savings (%)")
    ax2.set_ylabel("Parameter Savings (%)", color="#2ca02c", fontweight="bold")
    ax2.set_ylim(0, max(savings) * 1.3)

    # Unified Legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[Graph 1 Saved] Pareto curve saved to '{output_path}'.")


def plot_singular_value_spectra(cache_path="layer_analysis_data.pt", output_path="singular_value_spectra.png"):
    """
    Graph 2: Singular Value Decay Spectra (Attention vs. FFN Layers)
    """
    if not os.path.exists(cache_path):
        print(f"Warning: '{cache_path}' not found. Cannot plot spectra.")
        return

    data = torch.load(cache_path, weights_only=False)
    spectra_info = data["spectra_info"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Representative layers from middle block (Layer 3)
    target_layers = {
        "Attention Query (q_lin)": ("distilbert.transformer.layer.3.attention.q_lin", "#1f77b4", "-"),
        "Attention Key (k_lin)": ("distilbert.transformer.layer.3.attention.k_lin", "#17becf", "--"),
        "Attention Value (v_lin)": ("distilbert.transformer.layer.3.attention.v_lin", "#2ca02c", "-."),
        "Attention Output (out_lin)": ("distilbert.transformer.layer.3.attention.out_lin", "#d62728", "-"),
        "FFN Intermediate (lin1)": ("distilbert.transformer.layer.3.ffn.lin1", "#ff7f0e", "-"),
        "FFN Output (lin2)": ("distilbert.transformer.layer.3.ffn.lin2", "#9467bd", "--"),
    }

    # Left Plot: Normalized Singular Value Decay (Log-Scale)
    for label, (layer_key, color, style) in target_layers.items():
        if layer_key in spectra_info:
            sv = np.array(spectra_info[layer_key]["singular_values"])
            normalized_sv = sv / sv[0]  # Normalize by top singular value
            ranks = np.arange(1, len(normalized_sv) + 1)
            ax1.semilogy(ranks[:300], normalized_sv[:300], label=label, color=color, linestyle=style, linewidth=1.8)

    ax1.set_xlabel("Singular Value Index (Rank k)", fontweight="bold")
    ax1.set_ylabel("Normalized Singular Value (σ_k / σ_1) [Log Scale]", fontweight="bold")
    ax1.set_title("Singular Value Decay Spectra (Layer 3 Projections)", pad=10, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", framealpha=0.9, fontsize=9)

    # Right Plot: Cumulative Energy Retention Curves
    for label, (layer_key, color, style) in target_layers.items():
        if layer_key in spectra_info:
            energy = np.array(spectra_info[layer_key]["cumulative_energy"]) * 100.0
            ranks = np.arange(1, len(energy) + 1)
            ax2.plot(ranks[:300], energy[:300], label=label, color=color, linestyle=style, linewidth=1.8)

    ax2.axhline(90, color="gray", linestyle=":", linewidth=1.2, label="90% Energy Threshold")
    ax2.axhline(95, color="black", linestyle=":", linewidth=1.2, label="95% Energy Threshold")
    ax2.set_xlabel("Rank k (Number of Retained Singular Vectors)", fontweight="bold")
    ax2.set_ylabel("Cumulative Spectral Energy Retention (%)", fontweight="bold")
    ax2.set_title("Cumulative Singular Value Energy vs. Rank", pad=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", framealpha=0.9, fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[Graph 2 Saved] Singular value spectra saved to '{output_path}'.")


def plot_layer_sensitivity(cache_path="layer_analysis_data.pt", output_path="layer_sensitivity_barchart.png"):
    
    #Graph 3: Layer Sensitivity Ranking across all 36 Transformer Layers
    
    if not os.path.exists(cache_path):
        print(f"Warning: '{cache_path}' not found. Cannot plot sensitivities.")
        return

    data = torch.load(cache_path, weights_only=False)
    sensitivities = data["sensitivities"]

    # Sort layers by sensitivity descending
    sorted_items = sorted(sensitivities.items(), key=lambda x: x[1], reverse=True)
    names = [item[0].replace("distilbert.transformer.layer.", "L") for item in sorted_items]
    scores = [item[1] for item in sorted_items]

    # Assign distinct colors: Attention (Blue), FFN (Orange)
    colors = ["#1f77b4" if "attention" in name else "#ff7f0e" for name in names]

    fig, ax = plt.subplots(figsize=(13, 6))
    bars = ax.bar(range(len(scores)), scores, color=colors, width=0.7, edgecolor="black", linewidth=0.5)

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=80, ha="right", fontsize=8)
    ax.set_ylabel("Layer Sensitivity Score S_l (ΔAcc / ΔParams × 10^6)", fontweight="bold")
    ax.set_title("Layer-Wise Accuracy Sensitivity Profile (All 36 Linear Layers)", pad=14, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.6)

    # Annotate top 2 bottlenecks
    ax.annotate(f"Top Bottleneck:\n{scores[0]:.2f}", (0, scores[0]), xytext=(15, 5), textcoords="offset points", fontweight="bold", color="#d62728", arrowprops=dict(arrowstyle="->", color="#d62728"))

    # Custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#1f77b4", edgecolor="black", label="Attention Layers (q, k, v, out)"),
        Patch(facecolor="#ff7f0e", edgecolor="black", label="Feed-Forward Layers (lin1, lin2)"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[Graph 3 Saved] Layer sensitivity barchart saved to '{output_path}'.")


def main():
    print("Generating all research figures for Thesis Report...")
    plot_pareto_curve()
    plot_singular_value_spectra()
    plot_layer_sensitivity()
    print("\nAll figures generated successfully!")


if __name__ == "__main__":
    main()
