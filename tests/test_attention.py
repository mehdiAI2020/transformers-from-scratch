"""Unit tests for attention mechanisms."""

import torch
import pytest
from src.attention import (
    ScaledDotProductAttention,
    MultiHeadAttention,
    SelfAttention,
)


class TestScaledDotProductAttention:
    """Tests for scaled dot-product attention."""

    def test_output_shape(self):
        """Test that output shape is correct."""
        attention = ScaledDotProductAttention()
        batch_size, seq_len, d_k = 2, 8, 64

        q = torch.randn(batch_size, seq_len, d_k)
        k = torch.randn(batch_size, seq_len, d_k)
        v = torch.randn(batch_size, seq_len, d_k)

        output, weights = attention(q, k, v)

        assert output.shape == (batch_size, seq_len, d_k)
        assert weights.shape == (batch_size, seq_len, seq_len)

    def test_attention_weights_sum_to_one(self):
        """Test that attention weights form valid probability distribution."""
        attention = ScaledDotProductAttention()
        batch_size, seq_len, d_k = 2, 8, 64

        q = torch.randn(batch_size, seq_len, d_k)
        k = torch.randn(batch_size, seq_len, d_k)
        v = torch.randn(batch_size, seq_len, d_k)

        _, weights = attention(q, k, v)

        # Each row should sum to 1
        assert torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-5)

    def test_causal_mask(self):
        """Test that causal mask prevents future attention."""
        attention = ScaledDotProductAttention()
        batch_size, seq_len, d_k = 1, 4, 64

        q = torch.randn(batch_size, seq_len, d_k)
        k = torch.randn(batch_size, seq_len, d_k)
        v = torch.randn(batch_size, seq_len, d_k)

        # Create causal mask (lower triangular)
        mask = torch.tril(torch.ones(seq_len, seq_len))
        mask = mask.unsqueeze(0).unsqueeze(0)

        _, weights = attention(q, k, v, mask)

        # Check that weights are 0 for positions that should be masked
        assert (weights[0, 0, 1:, 0] == 0).all()  # Position 0 can't attend to future
        assert (weights[0, 0, 2:, 1] == 0).all()  # Position 1 can't attend to positions 2, 3


class TestMultiHeadAttention:
    """Tests for multi-head attention."""

    def test_output_shape(self):
        """Test output shape."""
        mha = MultiHeadAttention(d_model=64, num_heads=4)
        batch_size, seq_len = 2, 8

        x = torch.randn(batch_size, seq_len, 64)
        output, _ = mha(x, x, x)

        assert output.shape == (batch_size, seq_len, 64)

    def test_num_heads_constraint(self):
        """Test that d_model must be divisible by num_heads."""
        with pytest.raises(AssertionError):
            MultiHeadAttention(d_model=63, num_heads=4)

    def test_gradient_flow(self):
        """Test that gradients flow through attention."""
        mha = MultiHeadAttention(d_model=64, num_heads=4)
        x = torch.randn(2, 8, 64, requires_grad=True)

        output, _ = mha(x, x, x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None
        assert (x.grad != 0).any()


class TestSelfAttention:
    """Tests for self-attention."""

    def test_self_attention_equivalence(self):
        """Test that self-attention is equivalent to MHA with Q=K=V."""
        d_model, num_heads = 64, 4
        batch_size, seq_len = 2, 8

        sa = SelfAttention(d_model=d_model, num_heads=num_heads)
        mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)

        # Copy weights to ensure same computation
        mha.linear_q.weight.data = sa.linear_q.weight.data.clone()
        mha.linear_k.weight.data = sa.linear_k.weight.data.clone()
        mha.linear_v.weight.data = sa.linear_v.weight.data.clone()
        mha.linear_out.weight.data = sa.linear_out.weight.data.clone()

        x = torch.randn(batch_size, seq_len, d_model)

        sa_output, _ = sa(x)
        mha_output, _ = mha(x, x, x)

        assert torch.allclose(sa_output, mha_output, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
