"""
benchmark.py
Benchmarking utilities for parameter counting, model size in MB,and execution latency profiling (CPU and GPU)."""



import time
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
import numpy as np


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Returns the total and trainable parameter counts of the model.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total - trainable
    return {
        "total": total,
        "trainable": trainable,
        "non_trainable": non_trainable,
    }


def get_model_size_mb(model: nn.Module) -> float:
    """
    Computes the size of all model parameters and buffers in Megabytes (MB).
    """
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    size_mb = (param_size + buffer_size) / (1024 ** 2)
    return round(size_mb, 3)


def benchmark_latency(
    model: nn.Module,
    sample_inputs: Any,
    device: str = "cpu",
    warmup_runs: int = 15,
    benchmark_runs: int = 50,
) -> Dict[str, float]:
    """
    Measures the inference latency (mean, std, P95) of the model.
    Handles device synchronization properly for GPU.
    """
    model.eval()
    dev = torch.device(device)
    model.to(dev)

    # Helper to send sample input to device
    def to_device(x):
        if isinstance(x, torch.Tensor):
            return x.to(dev)
        elif isinstance(x, dict):
            return {k: to_device(v) for k, v in x.items()}
        elif isinstance(x, (list, tuple)):
            return [to_device(v) for v in x]
        return x

    inputs = to_device(sample_inputs)

    # Warmup runs
    with torch.no_grad():
        for _ in range(warmup_runs):
            if isinstance(inputs, dict):
                _ = model(**inputs)
            elif isinstance(inputs, (list, tuple)):
                _ = model(*inputs)
            else:
                _ = model(inputs)

            if dev.type == "cuda":
                torch.cuda.synchronize()

    # Benchmark runs
    latencies = []
    with torch.no_grad():
        for _ in range(benchmark_runs):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.perf_counter()

            if isinstance(inputs, dict):
                _ = model(**inputs)
            elif isinstance(inputs, (list, tuple)):
                _ = model(*inputs)
            else:
                _ = model(inputs)

            if dev.type == "cuda":
                torch.cuda.synchronize()
            end_time = time.perf_counter()

            latencies.append((end_time - start_time) * 1000.0)  # in milliseconds

    latencies = np.array(latencies)
    return {
        "mean_ms": float(np.mean(latencies)),
        "std_ms": float(np.std(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p50_ms": float(np.median(latencies)),
    }
