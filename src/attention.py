"""
Attention mechanisms for Transformers.

Implements scaled dot-product attention and multi-head attention from scratch,
without using PyTorch's high-level nn.MultiheadAttention.

Mathematical reference:
    Vaswani et al. (2017): "Attention Is All You Need"
    https://arxiv.org/abs/1706.03762
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    r"""
    Scaled dot-product attention mechanism.

    Computes attention weights as a softmax over scaled similarities between
    queries and keys, then uses these weights to aggregate values.

    Formula:
        $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

    The scaling factor $\sqrt{d_k}$ prevents the dot products from becoming
    too large (leading to vanishing gradients after softmax).

    Attributes:
        dropout: Dropout applied to attention weights. Default: 0.0
        scale: Scaling factor (typically $\sqrt{d_k}$). Computed automatically.
    """

    def __init__(self, dropout: float = 0.0) -> None:
        """
        Args:
            dropout: Dropout probability applied to attention weights.
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""
        Compute scaled dot-product attention.

        Args:
            query: Query tensor, shape (batch, ..., seq_len_q, d_k)
            key: Key tensor, shape (batch, ..., seq_len_k, d_k)
            value: Value tensor, shape (batch, ..., seq_len_v, d_v)
            mask: Optional attention mask, shape (batch, ..., seq_len_q, seq_len_k)
                  Set mask[i, j] to -inf to prevent attention to position j.

        Returns:
            output: Weighted value aggregation, shape (batch, ..., seq_len_q, d_v)
            attention_weights: Attention probability matrix, shape (batch, ..., seq_len_q, seq_len_k)
        """
        # Get dimension of key (d_k)
        d_k = query.shape[-1]

        # Compute attention scores: QK^T / sqrt(d_k)
        # Shape: (batch, ..., seq_len_q, seq_len_k)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        # Apply softmax to get attention weights
        # Shape: (batch, ..., seq_len_q, seq_len_k)
        attention_weights = F.softmax(scores, dim=-1)

        # Handle potential NaN values from softmax(inf)
        attention_weights = torch.nan_to_num(attention_weights, 0.0)

        # Apply dropout
        attention_weights = self.dropout(attention_weights)

        # Aggregate values: multiply attention weights by values
        # Shape: (batch, ..., seq_len_q, d_v)
        output = torch.matmul(attention_weights, value)

        return output, attention_weights


class MultiHeadAttention(nn.Module):
    r"""
    Multi-head self-attention mechanism.

    Instead of computing attention once with d_model dimensions, we compute
    h independent attention operations (heads) in parallel, each with dimension
    d_k = d_model / h. This allows the model to attend to different representation
    subspaces.

    Formula:
        $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O$$

    where:
        $$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

    Attributes:
        num_heads: Number of attention heads (h)
        d_model: Model dimension (must be divisible by num_heads)
        d_k: Dimension of each head (d_model / num_heads)
        linear_q, linear_k, linear_v: Linear projections for each head
        linear_out: Output projection
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
    ) -> None:
        """
        Args:
            d_model: Model dimension
            num_heads: Number of parallel attention heads
            dropout: Dropout probability
        """
        super().__init__()

        assert d_model % num_heads == 0, f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Linear projections for Q, K, V
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)

        # Output projection
        self.linear_out = nn.Linear(d_model, d_model)

        # Attention mechanism
        self.attention = ScaledDotProductAttention(dropout=dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""
        Compute multi-head attention.

        Args:
            query: Query tensor, shape (batch, seq_len_q, d_model)
            key: Key tensor, shape (batch, seq_len_k, d_model)
            value: Value tensor, shape (batch, seq_len_v, d_model)
            mask: Optional attention mask, shape (batch, 1, seq_len_q, seq_len_k)

        Returns:
            output: Concatenated attention heads, shape (batch, seq_len_q, d_model)
            attention_weights: Average attention weights across all heads
        """
        batch_size = query.shape[0]

        # Project and reshape to (batch, seq_len, num_heads, d_k)
        q = self.linear_q(query).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.linear_k(key).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.linear_v(value).view(batch_size, -1, self.num_heads, self.d_k)

        # Transpose to (batch, num_heads, seq_len, d_k) for parallel computation
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Apply scaled dot-product attention
        context, attention_weights = self.attention(q, k, v, mask)

        # Transpose back to (batch, seq_len, num_heads, d_k)
        context = context.transpose(1, 2).contiguous()

        # Concatenate heads: (batch, seq_len, d_model)
        context = context.view(batch_size, -1, self.d_model)

        # Final linear projection
        output = self.linear_out(context)

        # Average attention weights over heads for visualization
        attention_weights = attention_weights.mean(dim=1)

        return output, attention_weights


class SelfAttention(MultiHeadAttention):
    """
    Self-attention: attention where query, key, and value come from the same source.
    Inherits from MultiHeadAttention but Q=K=V.
    """

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""
        Compute self-attention.

        Args:
            x: Input tensor, shape (batch, seq_len, d_model)
            mask: Optional attention mask (e.g., causal mask)

        Returns:
            output: Self-attention output, shape (batch, seq_len, d_model)
            attention_weights: Attention weight matrix
        """
        return super().forward(x, x, x, mask)


def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Create a causal mask to prevent attention to future positions.

    Args:
        seq_len: Sequence length
        device: Device to place mask on

    Returns:
        mask: Lower triangular matrix (batch, 1, seq_len, seq_len)
              1.0 where attention is allowed, 0.0 otherwise
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


def create_padding_mask(
    tokens: torch.Tensor,
    pad_token: int = 0,
) -> torch.Tensor:
    """
    Create a padding mask to prevent attention to padding tokens.

    Args:
        tokens: Token indices, shape (batch, seq_len)
        pad_token: Token ID for padding

    Returns:
        mask: Binary mask (batch, 1, 1, seq_len)
              1.0 for real tokens, 0.0 for padding
    """
    mask = (tokens != pad_token).float()
    return mask.unsqueeze(1).unsqueeze(2)


if __name__ == "__main__":
    # Example usage
    batch_size, seq_len, d_model, num_heads = 2, 8, 64, 4

    # Create random input
    x = torch.randn(batch_size, seq_len, d_model)

    # Initialize multi-head attention
    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)

    # Forward pass
    output, attention_weights = mha(x, x, x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")
    print(f"Attention sums to 1: {attention_weights.sum(dim=-1).mean():.4f}")
