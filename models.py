"""
models.py
Transformer model architectures for SVD compression benchmarking:
1. Pure PyTorch Transformer Classifier (Explicit Linear Attention + FFN blocks)
2. HuggingFace DistilBERT wrapper for real NLP tasks (SST-2, IMDB, etc.)
"""

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExplicitSelfAttention(nn.Module):
    """
    Multi-head self-attention with explicit, separated nn.Linear layers for Q, K, V, and Output projections.
    This structure makes each weight matrix directly factorizable via SVD.
    """
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        # Explicit linear projections: Each is a distinct (embed_dim x embed_dim) matrix
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, embed_dim = x.shape

        # Linear projections
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn_weights = F.softmax(scores, dim=-1)

        context = torch.matmul(attn_weights, v)  # [B, heads, seq_len, head_dim]
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)

        return self.out_proj(context)


class TransformerBlock(nn.Module):
    """
    Standard Transformer Encoder block with explicit Self-Attention and FFN.
    FFN has two large linear layers:
      - ffn_up:   embed_dim -> ffn_dim (e.g. 256 -> 1024)
      - ffn_down: ffn_dim -> embed_dim (e.g. 1024 -> 256)
    """
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attn = ExplicitSelfAttention(embed_dim, num_heads)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        # Feed-Forward Network: Largest parameter consumers in Transformer
        self.ffn_up = nn.Linear(embed_dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pre-LN Self-Attention
        attn_out = self.attn(self.norm1(x), mask=mask)
        x = x + self.dropout(attn_out)

        # Pre-LN FFN
        ffn_out = self.ffn_down(F.gelu(self.ffn_up(self.norm2(x))))
        x = x + self.dropout(ffn_out)
        return x


class TransformerClassifier(nn.Module):
    """
    Complete pure-PyTorch Transformer Classifier.
    Used for text or sequence classification benchmarking.
    """
    def __init__(
        self,
        vocab_size: int = 10000,
        embed_dim: int = 256,
        num_heads: int = 4,
        ffn_dim: int = 1024,
        num_layers: int = 4,
        num_classes: int = 2,
        max_seq_len: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        # Classification head (Kept intact during SVD to preserve logits mapping)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        seq_len = x.shape[1]
        tokens = self.token_embed(x)
        h = self.dropout(tokens + self.pos_embed[:, :seq_len, :])

        for block in self.blocks:
            h = block(h, mask=mask)

        h = self.norm(h)
        # Mean pooling across sequence dimension
        pooled = h.mean(dim=1)
        logits = self.classifier(pooled)
        return logits
