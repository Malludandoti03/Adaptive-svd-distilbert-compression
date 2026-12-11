"""
svd_linear.py
Provides the low-rank SVD-factorized Linear module for PyTorch.
Replaces W in R^{m x n} with A @ B where:
  - B in R^{k x n} (First linear layer, no bias)
  - A in R^{m x k} (Second linear layer, retains original bias)
Symmetric square-root singular value scaling is applied:
  A = U_k * sqrt(Sigma_k)
  B = sqrt(Sigma_k) * V_k^T
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn


class SVDLinear(nn.Module):
    """
    Replaces a standard nn.Linear(in_features, out_features) layer
    with two factorized linear layers corresponding to truncated SVD:
        x -> Linear(in_features, rank, bias=False) -> Linear(rank, out_features, bias=bias)
        y = A(B(x)) + bias
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank

        # Layer B: Dimension reduction from in_features -> rank (No bias)
        self.linear_b = nn.Linear(
            in_features, rank, bias=False, device=device, dtype=dtype
        )

        # Layer A: Dimension expansion from rank -> out_features (Maintains bias)
        self.linear_a = nn.Linear(
            rank, out_features, bias=bias, device=device, dtype=dtype
        )

    @classmethod
    def from_linear(
        cls,
        original_linear: nn.Linear,
        rank: int,
        U: Optional[torch.Tensor] = None,
        S: Optional[torch.Tensor] = None,
        Vh: Optional[torch.Tensor] = None,
    ) -> "SVDLinear":
        """
        Constructs an SVDLinear layer by decomposing an existing nn.Linear layer.
        If precomputed SVD tensors (U, S, Vh) are provided, decomposition is skipped.
        
        Args:
            original_linear: The original nn.Linear layer to decompose.
            rank: The target truncation rank k.
            U: Optional precomputed left singular vectors (out_features x r).
            S: Optional precomputed singular values (r).
            Vh: Optional precomputed transposed right singular vectors (r x in_features).
        """
        in_features = original_linear.in_features
        out_features = original_linear.out_features
        has_bias = original_linear.bias is not None
        device = original_linear.weight.device
        dtype = original_linear.weight.dtype

        svd_layer = cls(
            in_features=in_features,
            out_features=out_features,
            rank=rank,
            bias=has_bias,
            device=device,
            dtype=dtype,
        )

        with torch.no_grad():
            W = original_linear.weight.data.clone().to(dtype=torch.float32)

            if U is None or S is None or Vh is None:
                # W has shape [out_features, in_features]
                U_full, S_full, Vh_full = torch.linalg.svd(W, full_matrices=False)
            else:
                U_full, S_full, Vh_full = U, S, Vh

            # Truncate to rank k
            k = min(rank, len(S_full))
            U_k = U_full[:, :k]             # [out_features, k]
            S_k = S_full[:k]               # [k]
            Vh_k = Vh_full[:k, :]           # [k, in_features]

            # Symmetric scaling: divide singular values equally using sqrt(Sigma)
            # This balances gradient norm flow between layer A and layer B
            sqrt_S = torch.sqrt(S_k)
            sqrt_S_col = sqrt_S.unsqueeze(1) # [k, 1]
            sqrt_S_row = sqrt_S.unsqueeze(0) # [1, k]

            # B = sqrt(S) * Vh  -> [k, in_features]
            weight_b = sqrt_S_col * Vh_k
            # A = U * sqrt(S)   -> [out_features, k]
            weight_a = U_k * sqrt_S_row

            svd_layer.linear_b.weight.copy_(weight_b.to(dtype=dtype))
            svd_layer.linear_a.weight.copy_(weight_a.to(dtype=dtype))

            if has_bias:
                svd_layer.linear_a.bias.copy_(original_linear.bias.data)

        return svd_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in_features]
        # linear_b(x): [..., rank]
        # linear_a(linear_b(x)): [..., out_features]
        return self.linear_a(self.linear_b(x))

    @property
    def original_param_count(self) -> int:
        bias_count = self.out_features if self.linear_a.bias is not None else 0
        return (self.in_features * self.out_features) + bias_count

    @property
    def compressed_param_count(self) -> int:
        bias_count = self.out_features if self.linear_a.bias is not None else 0
        return (self.rank * (self.in_features + self.out_features)) + bias_count

    @property
    def compression_ratio(self) -> float:
        return self.original_param_count / max(self.compressed_param_count, 1)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, param_compression={self.compression_ratio:.2f}x "
            f"({self.original_param_count:,} -> {self.compressed_param_count:,})"
        )
