# Accuracy-Constrained, Layer-Wise Adaptive SVD Compression of Transformers

**B.Tech Mathematics & Computing Final Year Major Project**

This repository contains the complete PyTorch implementation for **Adaptive Layer-Wise SVD Compression** applied to Transformer architectures.

---

##  Project Structure

```
svd_transformer_compression/
├── svd_linear.py                # SVD-factorized Linear module with symmetric sqrt(Sigma) scaling
├── adaptive_svd.py              # Core algorithm: SVD profiling, sensitivity analysis, adaptive rank search
├── models.py                    # Transformer architecture with explicit linear attention and FFN blocks
├── benchmark.py                 # Parameter counting, in-memory model size (MB), and latency profiling
├── main.py                      # Complete end-to-end pipeline with synthetic/modular data
├── huggingface_distilbert_demo.py # Real-world NLP demo using HuggingFace DistilBERT on SST-2
└── requirements.txt             # Python dependencies
```

---

##  Mathematical Principles

### 1. Low-Rank Factorization
For any weight matrix $W_l \in \mathbb{R}^{m \times n}$:
$$W_l \approx U_k \Sigma_k V_k^T$$
Symmetric singular value absorption prevents gradient vanishing:
$$A = U_k \sqrt{\Sigma_k} \in \mathbb{R}^{m \times k}, \quad B = \sqrt{\Sigma_k} V_k^T \in \mathbb{R}^{k \times n}$$
$$y = A(B(x)) + b$$

### 2. Parameter Break-Even Bound
Factorization only saves parameters if:
$$k < \left\lfloor \frac{m \cdot n}{m + n} \right\rfloor$$

### 3. Layer Sensitivity Metric
$$S_l = \frac{\Delta \mathcal{A}_l}{\Delta \text{Params}_l} \times 10^6$$
Layers with high sensitivity are allocated high energy thresholds (e.g. 98%), while robust layers are aggressively compressed (e.g. 80-85%).

---

##  How to Run

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run End-to-End Pipeline
```bash
python main.py --max_acc_drop 1.5 --device cpu
```

### Step 3: Run HuggingFace Pretrained DistilBERT Experiment
```bash
python huggingface_distilbert_demo.py --max_acc_drop 1.0 --device cuda
```
## Download link from pre-release page
## Pretrained Model

The compressed DistilBERT checkpoint (about 229 MB) is available on the
[Releases page](https://github.com/Malludandoti03/Adaptive-svd-distilbert-compression/releases).
Download `distilbert_svd_compressed.pth` and place it in the project root.

## Results

![Pareto Tradeoff](pareto_tradeoff_curve.png)
![Layer Sensitivity](layer_sensitivity_barchart.png)
![Singular Value Spectra](singular_value_spectra.png)
