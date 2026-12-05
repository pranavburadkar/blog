+++
date = '2026-11-16T10:00:00+05:30'
title = 'What Actually Changed Since 2017: RoPE, GQA, SwiGLU, and Sparse MoE'
description = 'An engineering diff between the 2017 Transformer and modern checkpoints like Llama 3, Mixtral, and DeepSeek-V3, covering RMSNorm, RoPE, GQA/MLA KV-cache math, SwiGLU widths, and auxiliary-loss-free MoE routing.'
tags = ['AI', 'LLMs', 'Transformers', 'Architecture', 'Deep Learning']
categories = ['Technology']
series = ['AI Guides']
math = true
draft = false
+++

If you followed [The Evolution of NLP: A 7-Level Roadmap](/posts/evolution-of-nlp-text-to-transformers/) up to the 2017 Transformer and then opened `modeling_llama.py` or DeepSeek-V3's `config.json`, almost nothing inside the block looks the same anymore. There is no sinusoidal table added at layer 0, no `LayerNorm`, no `ReLU`, no linear biases, and the feed-forward network has three weight matrices with a weird width like `14,336`.

Those replacements came out of hitting hardware and optimization walls once models moved past 32 layers and 8k contexts. Deep Post-Norm stacks struggled with gradient flow, additive positions degraded past the training window, full multi-head KV caches filled VRAM before batch size reached single digits, and dense MLPs forced every token through every weight.

![Geometric architectural schematic of RoPE rotations, grouped attention blocks, and sparse routing](llm-architecture-hero.jpg)

Let's walk through the five architectural diffs separating Vaswani et al. (2017) from Llama 3 (`arXiv:2407.21783`), Mixtral 8x7B (`arXiv:2401.04088`), and DeepSeek-V3 (`arXiv:2412.19437`), working out the actual tensor shapes, byte counts, and PyTorch code along the way.

## The 2017-to-2026 Transformer Diff

Modern open-weight LLMs are decoder-only causal Transformers built from identical blocks. Five changes inside each block account for nearly all the architectural distance from 2017.

| Component | 2017 Transformer | Modern LLM (Llama 3 / DeepSeek-V3) | Why It Won |
| :--- | :--- | :--- | :--- |
| **Norm** | Post-Norm `LayerNorm` | Pre-Norm `RMSNorm` (no $\mu$, no $\beta$) | Clean residual gradient path; faster kernels |
| **Position** | Additive sinusoids at layer 0 | `RoPE` 2D rotations on $Q, K$ per layer | Relative dot products; FlashAttention-friendly |
| **KV Heads** | MHA (`n_kv = n_q`) | `GQA` (Llama 3) or `MLA` (DeepSeek-V3) | 4x to 8x+ smaller KV cache and decode I/O |
| **FFN** | 2-matrix `ReLU` ($d_{\text{ff}} = 4d$) | 3-matrix bias-free `SwiGLU` ($\frac{8}{3}d$ to $3.5d$) | Better quality per FLOP via gating |
| **Scaling** | Dense FFN (all weights active) | Dense or Sparse `MoE` (Top-$K$ + shared) | Decouples total capacity from token FLOPs |

![2017 Vanilla Transformer block vs Modern LLM block architecture diff](transformer-2017-vs-modern.svg "Side-by-side block diff: 2017 Transformer vs. modern Llama-3 / DeepSeek architecture")

Most checkpoints also drop linear biases (`bias=False`) across attention and FFN projections (Qwen's QKV projections are the main exception), removing minor elementwise ops with no quality loss.

## 1. Pre-Norm and RMSNorm: Gradient Flow and Kernel Bandwidth

The 2017 Transformer applied `LayerNorm` *after* the residual add (Post-Norm):

$$x_{l+1} = \text{LayerNorm}\left(x_l + f(x_l)\right)$$

At 6 layers that trains fine. At 32 or 80 layers, every skip connection passes through a normalization Jacobian, so gradients near the output start large while gradients near layer 0 vanish unless you nurse a fragile learning-rate warmup.

Pre-Norm moves normalization *inside* the residual branch:

$$x_{l+1} = x_l + f\left(\text{RMSNorm}(x_l)\right)$$

Now $\partial x_L / \partial x_l$ always keeps a direct identity term $I$, letting gradients reach early layers from step one (you just add one final norm right before the LM head).

Alongside moving to Pre-Norm, modern checkpoints replace `LayerNorm` with `RMSNorm` (Zhang & Sennrich, `arXiv:1910.07467`). Instead of subtracting the mean $\mu$ and adding a bias $\beta$, `RMSNorm` only rescales by root-mean-square magnitude:

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \gamma$$

Normalization layers are memory-bandwidth bound, so dropping mean-centering and $\beta$ cuts kernel runtime by 7% to 64% while matching `LayerNorm` perplexity. Rescaling activation magnitude does almost all the stabilization work on its own.

```python
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()  # Avoid BF16 rounding drift during reduction
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).type_as(x) * self.weight
```

Always upcast to FP32 before that mean-square reduction in BF16 training and serving (see [Mixed Precision Training](/posts/mixed-precision-training/)). Summing `4,096` or `8,192` squared floats in BF16's 7-bit mantissa accumulates rounding drift before `rsqrt` even runs.

## 2. RoPE: Relative Positions Without an Attention Bias Matrix

Adding sinusoidal position vectors $p_m$ to token embeddings $e_m$ at layer 0 mixes content and position cross-terms inside $(W_Q(e_m + p_m))^T (W_K(e_n + p_n))$, weakens across deep stacks, and breaks outside the training window. Adding explicit relative biases to the $N \times N$ score matrix (T5, ALiBi) avoids that, but introduces $O(N^2)$ bias handling that complicates fused kernels like FlashAttention.

Rotary Position Embeddings (`RoPE`, Su et al., `arXiv:2104.09864`) rotate $Q$ and $K$ inside every attention layer while leaving $V$ untouched. Split a head of even width $d_h$ (`128` in Llama 3) into $d_h/2$ channel pairs indexed by $i \in \{0, \dots, d_h/2 - 1\}$, each with frequency:

$$\theta_i = b^{-2i / d_h}$$

At token position $m$, pair $i$ is rotated by angle $m \theta_i$:

$$R_{\Theta, m}^{(i)} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}$$

Stacking these $d_h/2$ blocks forms an orthogonal matrix $R_{\Theta, m}^{d_h}$ that preserves norms and satisfies $R(\alpha)^T R(\beta) = R(\beta - \alpha)$. Taking the dot product of rotated query $q$ at position $m$ and key $k$ at position $n$ gives:

$$(R_{\Theta, m}^{d_h} q)^T (R_{\Theta, n}^{d_h} k) = q^T R_{\Theta, n - m}^{d_h} k$$

Attention scores depend strictly on the relative distance $(n - m)$, allocate zero extra bias memory, and feed straight into FlashAttention.

### Why Llama 3 Raised `rope_theta` From 10,000 to 500,000

Each pair $i$ has wavelength $\lambda_i = 2\pi / \theta_i = 2\pi \cdot b^{2i / d_h}$. For $d_h = 128$, the fastest pair ($i = 0$) always cycles every `6.28` tokens for local syntax. Look at the slowest pair ($i = 63$, exponent $126/128$):

- With `rope_theta = 10,000` (Llama 1/2): $\lambda_{63} \approx 54{,}410$ tokens. Mid-frequency channels wrap multiple times before 32k context, causing phase collisions on distant tokens.
- With `rope_theta = 500,000` (Llama 3): $\lambda_{63} \approx 2{,}559{,}196$ tokens, so low-frequency channels stay well within a single cycle across 8k (Llama 3) and 128k (Llama 3.1) windows.

### The Porting Bug: Adjacent Pairs vs. `rotate_half`

One detail routinely trips people up when porting weights or writing custom kernels: Meta's reference code pairs *adjacent* channels `(x[..., 0::2], x[..., 1::2])` via `torch.view_as_complex`, while Hugging Face `transformers` pairs the *first half with the second half* `(x[..., :d_h//2], x[..., d_h//2:])` via `rotate_half`.

Both layouts are mathematically equivalent *only* if the rows of $W_Q$ and $W_K$ are permuted during checkpoint conversion. Feed unpermuted Meta weights into a `rotate_half` kernel and shapes match without errors, but the model emits garbage logits.

```python
def precompute_rope(seq_len: int, head_dim: int, theta: float = 500_000.0, device="cuda"):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)  # [N, D_h // 2]
    emb = torch.cat([freqs, freqs], dim=-1)                                      # [N, D_h]
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)

def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q: [B, n_q, N, D_h], k: [B, n_kv, N, D_h], cos/sin: [1, 1, N, D_h] (FP32)
    q_rot = (q.float() * cos) + (rotate_half(q.float()) * sin)
    k_rot = (k.float() * cos) + (rotate_half(k.float()) * sin)
    return q_rot.type_as(q), k_rot.type_as(k)
```

Notice that `cos` and `sin` (`[1, 1, N, D_h]`) broadcast cleanly across `q` and `k` even when `n_q != n_kv` under Grouped-Query Attention.

## 3. GQA and DeepSeek MLA: Stopping the KV Cache From Eating VRAM

During decoding, every generated token reads all model weights plus the full KV cache from HBM. As covered in [LLM Serving: Quantization, KV Caching, and Continuous Batching](/posts/understanding-llm-optimization/), KV cache footprint dictates both decode speed and maximum concurrent batch size.

With $L$ layers, $n_{\text{kv}}$ KV heads, head width $d_h$, sequence length $S$, batch size $B$, and $b$ bytes per element ($b = 2$ for BF16), exact cache size is:

$$\text{KV}_{\text{bytes}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot S \cdot B \cdot b$$

Under 2017 Multi-Head Attention (MHA), $n_{\text{kv}} = n_q$. Multi-Query Attention (MQA, Shazeer 2019) drops to $n_{\text{kv}} = 1$, which saves maximum memory at occasional quality cost. Grouped-Query Attention (GQA, Ainslie et al. 2023) shares each KV head across $n_q / n_{\text{kv}}$ query heads: Llama 3 8B uses `32` query / `8` KV heads (4:1), and Llama 3 70B uses `64` query / `8` KV heads (8:1).

DeepSeek-V3 (`arXiv:2412.19437`) pushes compression further with **Multi-Head Latent Attention (MLA)**. Instead of storing separate $K$ and $V$ tensors per head, MLA projects the hidden state into one shared low-rank latent $c_t^{KV}$ ($d_c = 512$) plus a small decoupled RoPE key $k_t^R$ ($d_h^R = 64$). At decode time, the up-projections $W^{UK}$ and $W^{UV}$ absorb algebraically into $W^Q$ and $W^O$, so each layer caches just `576` scalars per token total.

Plugging in BF16 ($b = 2$, $B = 1$) across Llama 3 and DeepSeek-V3 gives:

| Model & Attention | Layers ($L$) | Cached Width / Layer | Bytes / Token | 8k Context | 32k Context |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Llama 3 8B (MHA, hyp.)** | 32 | $2 \times 32 \times 128 = 8{,}192$ | 512 KiB | **4.00 GiB** | **16.00 GiB** |
| **Llama 3 8B (GQA, 4:1)** | 32 | $2 \times 8 \times 128 = 2{,}048$ | 128 KiB | **1.00 GiB** | **4.00 GiB** |
| **Llama 3 8B (MQA, hyp.)** | 32 | $2 \times 1 \times 128 = 256$ | 16 KiB | **128 MiB** | **512 MiB** |
| **Llama 3 70B (MHA, hyp.)** | 80 | $2 \times 64 \times 128 = 16{,}384$ | 2.50 MiB | **20.00 GiB** | **80.00 GiB** |
| **Llama 3 70B (GQA, 8:1)** | 80 | $2 \times 8 \times 128 = 2{,}048$ | 320 KiB | **2.50 GiB** | **10.00 GiB** |
| **DeepSeek-V3 671B (MLA)** | 61 | $512 + 64 = 576$ | 68.625 KiB | **0.54 GiB** | **2.14 GiB** |

![MHA vs GQA vs MQA vs DeepSeek MLA head grouping and 8k context KV cache size comparison](mha-vs-gqa-kv-cache.svg "BF16 KV-cache footprint at 8k context across MHA, GQA, MQA, and DeepSeek-V3 MLA")

Check that bottom row: DeepSeek-V3 (671B parameters, 61 layers) needs just **0.54 GiB** (`549 MiB`) of BF16 KV cache at 8k context, equivalent to `2.25` KV heads of dimension `128` and roughly half of Llama 3 8B (`1.00 GiB`). Without GQA, a single 32k request on Llama 3 70B would burn `80.00 GiB` on KV cache alone.

## 4. SwiGLU: Three Matrices and Non-Power-of-Two Widths

The 2017 MLP used two linear layers and `ReLU` with $d_{\text{ff}} = 4d$, totaling $2 \cdot d \cdot 4d = 8d^2$ parameters per layer. Following Shazeer (`arXiv:2002.05202`), modern LLMs use bias-free **SwiGLU**, which gates one linear projection with `SiLU` ($\text{SiLU}(z) = z \cdot \sigma(z)$) applied to another:

$$\text{SwiGLU}(x) = \left(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$$

Adding $W_{\text{gate}}$ gives **three** matrices totaling $3 d \cdot d_{\text{ff}}$ parameters. Matching the classic $8d^2$ parameter count forces:

$$3 d \cdot d_{\text{ff}} = 8 d^2 \implies d_{\text{ff}} = \frac{8}{3} d$$

That explains the strange `intermediate_size` values in Hugging Face configs. Llama 1 and 2 7B ($d = 4096$) computed $\frac{8}{3} \cdot 4096 = 10{,}922.67$ and rounded up to a multiple of `256` to get **`11,008`**. For Llama 3, GQA saved `25.17M` parameters per layer in 8B (`805M` across 32 layers) by shrinking $W_K$ and $W_V$. Meta reinvested that budget into the FFN with `ffn_dim_multiplier = 1.3`, rounded up to multiples of `1024`: **`14,336`** ($3.5d$) for 8B and **`28,672`** ($3.5d$) for 70B.

```python
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.w_gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w_up   = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w_down = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

Serving engines like vLLM fuse `w_gate` and `w_up` into one `[hidden_size, 2 * intermediate_size]` matmul so the input tensor is read from HBM once instead of twice.

## 5. Sparse MoE: Decoupling Parameter Count From Per-Token FLOPs

Dense models tie total knowledge capacity 1:1 with per-token compute. Sparse Mixture-of-Experts (MoE) replaces the dense SwiGLU block with $N$ independent SwiGLU experts and a router that activates only $K \ll N$ experts per token.

- **Mixtral 8x7B (`arXiv:2401.04088`):** `46.7B` total / **`12.9B` active** parameters (`8` coarse experts, Top-`2` routing).
- **DeepSeek-V3 (`arXiv:2412.19437`):** `671B` total / **`37B` active** parameters across 58 MoE layers (first 3 layers stay dense). Uses **1 always-on shared expert** (absorbing common syntax so routed experts don't duplicate it) plus **256 fine-grained routed experts** with **Top-8** selection.

### Routing Collapse and Auxiliary-Loss-Free Balancing

Without load balancing, MoE routers collapse: a few experts capture most tokens, improve faster, and starve the rest, creating GPU stragglers under Expert Parallelism. Switch Transformer and Mixtral add a differentiable auxiliary loss:

$$\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i P_i$$

where $f_i$ is the token fraction sent to expert $i$ and $P_i$ is its mean router probability. Tuning $\alpha$ is a trade-off: too low causes collapse; too high means $\mathcal{L}_{\text{aux}}$ gradients actively fight the language modeling loss and hurt perplexity.

DeepSeek-V3 avoids that gradient conflict with **auxiliary-loss-free balancing**. The router computes sigmoid affinities $s_{i,t} = \sigma(u_t^T e_i)$ and tracks a per-expert bias $b_i$ updated outside backprop after each step ($b_i \leftarrow b_i - \gamma$ if overloaded, $+\gamma$ if underloaded). That bias participates in the Top-$K$ selection check, while the normalized gating weight $g_{i,t}$ uses the raw affinity $s_{i,t}$:

$$g'_{i,t} = \begin{cases} s_{i,t}, & s_{i,t} + b_i \in \text{TopK}\left(\{s_{j,t} + b_j\}_{j=1}^{N_r},\; K\right) \\ 0, & \text{otherwise} \end{cases}, \qquad g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}$$

```mermaid
flowchart LR
    U["Token state u_t"] --> S["Shared Expert (always on)"]
    U --> R["Router affinity: s_i = sigmoid(u_t . e_i)"]
    R --> T["Selection path: Top-K over (s_i + b_i)"]
    R --> G["Weighting path: normalize raw s_i only"]
    T -->|"selected expert IDs"| E["K of 256 Routed SwiGLU Experts"]
    G -->|"unbiased weights g_i"| M["Weighted sum + residual"]
    E --> M
    S --> M
    M --> O["MoE layer output"]
```

With no heavy batch-level balancing gradient fighting the router weights (just a tiny sequence-wise term $\alpha = 0.0001$), load stays balanced across expert GPUs while gating weights optimize directly for next-token prediction.

## Reading Any `config.json` in 30 Seconds

When a new open-weight model drops, you can estimate its serving footprint from `config.json` before pulling down a 16 GB or 40 GB checkpoint. Check three groups of fields:

1. **KV pressure:** `num_hidden_layers`, `hidden_size`, `num_attention_heads`, `num_key_value_heads`, and any explicit `head_dim` (models like Gemma 2 and Qwen3 decouple `head_dim` from `hidden_size // num_attention_heads`), or `kv_lora_rank` + `qk_rope_head_dim` for MLA.
2. **Context scaling:** `rope_theta` (`10000.0` vs. `500000.0`+) and `max_position_embeddings`.
3. **Compute vs. VRAM:** `intermediate_size` and `num_local_experts` / `num_experts_per_tok` (MoE checkpoints still require VRAM for *all* experts even though decode latency scales with active parameters).

Run any GQA config through this estimator before starting a local server:

```python
def kv_cache_gib(cfg: dict, seq_len: int, batch_size: int = 1, dtype_bytes: int = 2) -> float:
    layers = cfg["num_hidden_layers"]
    head_dim = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    n_kv = cfg.get("num_key_value_heads", cfg["num_attention_heads"])
    return (2 * layers * n_kv * head_dim * seq_len * batch_size * dtype_bytes) / (1024 ** 3)

llama3_8b = {
    "num_hidden_layers": 32,
    "hidden_size": 4096,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
}
print(f"8k, B=1:  {kv_cache_gib(llama3_8b, 8192, batch_size=1):.2f} GiB")   # 1.00 GiB
print(f"8k, B=12: {kv_cache_gib(llama3_8b, 8192, batch_size=12):.2f} GiB")  # 12.00 GiB
```

On a 32 GB RTX 5090, BF16 Llama 3 8B weights consume ~`15.0 GiB` (`8.03B * 2 bytes`), leaving room for `12` concurrent 8k sequences in unquantized BF16 KV cache. Under 2017 MHA (`4.00 GiB` per 8k request), that same card would OOM past `3` requests. Next time a new model drops with a benchmark chart, open `config.json` first and run the byte math yourself.

---

*Part of the [AI Guides series](/series/ai-guides/). Start with [The Evolution of NLP: A 7-Level Roadmap](/posts/evolution-of-nlp-text-to-transformers/) for the path to 2017, or read [LLM Serving: Quantization, KV Caching, and Continuous Batching](/posts/understanding-llm-optimization/) for how inference engines schedule this KV cache in production.*
