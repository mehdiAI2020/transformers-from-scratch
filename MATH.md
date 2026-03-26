# Mathematical Foundations of Transformers

This document contains the complete mathematical derivations underlying the Transformer architecture.

## Table of Contents
1. [Attention Mechanism](#attention)
2. [Multi-Head Attention](#multi-head)
3. [Positional Encodings](#pos-encoding)
4. [Training Dynamics](#training)

---

## Attention Mechanism {#attention}

### Motivation: Retrieval as Soft Matching

Traditional sequence models (RNNs) process tokens sequentially, which is:
- Inefficient (cannot parallelize)
- Limited by gradient flow over long distances

Attention provides a **soft retrieval mechanism** where each position can directly access any other position.

### Scaled Dot-Product Attention

**Formula:**
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

where:
- $Q \in \mathbb{R}^{n \times d_k}$: Query matrix (what we're looking for)
- $K \in \mathbb{R}^{m \times d_k}$: Key matrix (what's available)
- $V \in \mathbb{R}^{m \times d_v}$: Value matrix (the information)
- $n$: Query sequence length
- $m$: Key/value sequence length

**Step-by-step:**

1. **Compute similarities**: $S = QK^T \in \mathbb{R}^{n \times m}$
   - $S_{ij}$ = dot product between query $i$ and key $j$

2. **Scale by $\sqrt{d_k}$**: $\frac{S}{\sqrt{d_k}}$
   - Prevents dot products from becoming too large
   - Justification: if components are $\mathcal{N}(0,1)$, then $QK^T \sim \mathcal{N}(0, d_k)$
   - Scaling to variance 1 prevents saturation of softmax

3. **Softmax**: $\alpha = \text{softmax}(\frac{S}{\sqrt{d_k}}) \in \mathbb{R}^{n \times m}$
   - Each row sums to 1 (valid probability distribution)
   - $\alpha_{ij}$ = probability of attending to position $j$ from position $i$

4. **Weight values**: $O = \alpha V \in \mathbb{R}^{n \times d_v}$
   - Weighted combination of values

### Gradient Flow

**Advantages over RNNs:**
- Maximum path length between positions: **1** (direct connection)
- In RNNs: **n** (sequential, causes gradient vanishing/explosion)

This explains Transformers' superior long-range dependency modeling.

---

## Multi-Head Attention {#multi-head}

Instead of one attention head, use $h$ heads in parallel.

**Formula:**
$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, ..., \text{head}_h) W^O$$

where:
$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

and $W_i^Q, W_i^K, W_i^V \in \mathbb{R}^{d_{model} \times d_k}$ are learned linear projections.

### Why Multiple Heads?

1. **Ensemble effect**: Multiple "experts" attending to different aspects
2. **Representation subspaces**: Each head focuses on different features
3. **Empirical performance**: 8 heads significantly outperforms 1 head

### Computational Complexity

- Single head: $O(n^2 d_k)$ for all $n \times n$ comparisons
- Multi-head: $O(h \cdot n^2 \cdot (d_k/h)) = O(n^2 d_k)$ total
- **No additional complexity!** Just reorganized computation

---

## Positional Encodings {#pos-encoding}

Attention is **position-invariant** (permutation-equivariant). To distinguish positions, we add positional information.

### Sinusoidal Positional Encoding

**Formula:**
$$PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d_{model}})$$
$$PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d_{model}})$$

**Properties:**
- Different frequencies for different dimensions
- Unique encoding for each position
- Relative position information: $PE_{pos+k}$ can be computed from $PE_{pos}$ via linear transformation

---

## Training Dynamics {#training}

### Layer Normalization

**Formula:**
$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

where:
- $\mu, \sigma$: Mean and variance of $x$ across the feature dimension
- $\gamma, \beta$: Learned scale and shift parameters

**Why Pre-LN (LN before attention)?**
- Improves gradient flow in deep networks
- Allows training of very deep Transformers (50+ layers)

### Residual Connections

**Formula:**
$$y = \text{Sublayer}(x) + x$$

**Benefit**: Gradient can flow directly through residual connections, mitigating vanishing gradients.

---

(Continued derivations and proofs...)

---

**For full mathematical details, see referenced papers in README.md**
