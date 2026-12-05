+++
date = '2026-12-03T11:00:00+05:30'
title = 'FlashAttention & GPU Memory Walls: Why Your Transformer Is Starving for Bandwidth'
description = 'Why standard attention leaves modern Tensor Cores idle, how FlashAttention fuses tiling with online safe softmax inside on-chip SRAM, what changed in FlashAttention-2 and 3, and how the memory wall behaves on A100, H100, and RTX 5090.'
tags = ['AI', 'CUDA', 'FlashAttention', 'GPU', 'Optimization', 'PyTorch']
categories = ['Technology']
series = ['AI Guides']
math = true
draft = false
+++

Run a long-context Transformer without fused attention and `nvidia-smi` will mislead you. VRAM sits pinned at 30 out of 32 GB on an RTX 5090 (or 78 GB on an A100) while GPU utilization reads `99%`. All that counter measures is whether at least one CUDA kernel was active on the GPU; it says nothing about whether the Tensor Cores were doing useful math. Pull the same run up in Nsight Compute (`ncu`) and the real bottleneck shows up right away: Tensor Core throughput barely moves while the memory bus is pegged near 100%, copying huge $N \times N$ intermediate matrices back and forth between global VRAM and the streaming multiprocessors.

GPU matrix-multiply throughput has grown an order of magnitude faster than DRAM bandwidth since Volta, so counting FLOPs no longer predicts wall-clock latency. Standard scaled dot-product attention sits on the wrong side of that gap, and FlashAttention (Dao et al., 2022) fixes it with zero mathematical approximation.

![Isometric schematic of GPU HBM plane streaming tiled matrix blocks into an on-chip SRAM compute core](flashattention-hero.jpg)

## The GPU Memory Hierarchy and the Roofline Ridge Point

GPU memory is organized in strict capacity-versus-bandwidth tiers. At the base sits global memory: 80 GB of HBM2e/HBM3 on datacenter cards or 32 GB of GDDR7 on an RTX 5090, delivering a few terabytes per second at hundreds of cycles of latency. Above it sit a shared L2 cache (40 to 96 MB), per-SM on-chip SRAM partitioned into L1 cache and shared memory (SMEM, 128 to 256 KB per SM), and the register file feeding Tensor Cores directly at tens of terabytes per second.

Whether a CUDA kernel actually saturates compute depends on its **arithmetic intensity** $I = \text{FLOPs} / \text{Bytes}$ transferred from global memory. Under the Roofline model (Williams et al., 2009), attainable throughput is capped by whichever ceiling hits first:

$$\text{Attainable Perf} = \min\left(\text{Peak FLOPS},\; I \times \text{Peak Memory Bandwidth}\right)$$

The crossover is the **ridge point** $I^* = \text{Peak FLOPS} / \text{Peak Bandwidth}$. Below $I^*$, a kernel is **memory-bandwidth bound** and Tensor Cores stall waiting for bytes. Above $I^*$, compute takes over.

| GPU (`arch`) | SMs | Global Memory & Bandwidth | Dense BF16 Peak (FP32 Acc) | BF16 Ridge $I^*$ | L1+SMEM / SM (Max SMEM) | L2 Cache |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **A100 80GB SXM4 (`sm_80`)** | 108 | 80 GB HBM2e @ **2.039 TB/s** | **312 TFLOPS** | **153.0 FLOPs/byte** | 192 KB (164 KB) | 40 MB |
| **H100 80GB SXM5 (`sm_90`)** | 132 | 80 GB HBM3 @ **3.350 TB/s** | **989.4 TFLOPS** *(1,979 FP8)* | **295.3 FLOPs/byte** *(590.7 FP8)* | 256 KB (228 KB) | 50 MB |
| **RTX 5090 (`sm_120`, GB202)** | 170 | 32 GB GDDR7 @ **1.792 TB/s** | **209.5 TFLOPS** *(419.0 FP16-acc)* | **116.9 FLOPs/byte** *(233.8 FP16-acc)* | 128 KB (99 KB) | **96 MB** |

![GPU memory hierarchy and arithmetic intensity roofline across RTX 5090, A100, and H100](gpu-memory-hierarchy-roofline.svg "GPU memory tiers and BF16 arithmetic intensity ridge points for RTX 5090, A100, and H100")

From A100 to H100, dense BF16 compute jumped **3.17x** (`312` to `989.4 TFLOPS`) while HBM bandwidth grew just **1.64x** (`2.039` to `3.350 TB/s`), nearly doubling the ridge point to `295.3` FLOPs/byte. Every hardware generation penalizes unoptimized HBM reads harder than the last.

Testing locally on my RTX 5090 turns up two hardware quirks that datacenter benchmarks gloss over. First, consumer GeForce silicon halves dense Tensor Core throughput when accumulating in FP32 (`209.5 TFLOPS` vs `419.0 TFLOPS` with FP16 accumulate). Because BF16 training and stable attention dot products require FP32 accumulators (see [Mixed Precision Training: FP16 and BF16](/posts/mixed-precision-training/)), the honest BF16 ridge point on an RTX 5090 is `116.9` FLOPs/byte. Second, each GB202 SM only has `128 KB` of L1/SMEM (`99 KB` max SMEM per block) versus Hopper's `256 KB/SM` (`228 KB` max SMEM), which tightens on-chip tile sizes for wide head dimensions. The trade-off is a massive `96 MB` L2 cache (nearly 2x H100's `50 MB`), which absorbs repeated key/value reads at moderate sequence lengths before traffic hits GDDR7.

## Where Standard Attention Wastes Bandwidth and VRAM

For a single head with $Q, K, V \in \mathbb{R}^{N \times d}$ in BF16 ($b = 2$ bytes/element), standard attention runs three separate operations:

$$S = \frac{1}{\sqrt{d}} Q K^T \in \mathbb{R}^{N \times N}, \qquad P = \operatorname{softmax}(S) \in \mathbb{R}^{N \times N}, \qquad O = P V \in \mathbb{R}^{N \times d}$$

In naive PyTorch, each step dispatches its own CUDA kernel and writes its full output back to global memory:

```mermaid
flowchart TB
    subgraph STD["Standard Attention: 4 Separate N×N HBM Trips"]
        direction LR
        QKV1["Q, K (HBM)"] -->|"1. GEMM: write S (N×N)"| SHBM["S in HBM"]
        SHBM -->|"2. Read S (N×N)"| SOFT["Softmax Kernel"]
        SOFT -->|"3. Write P (N×N)"| PHBM["P in HBM"]
        PHBM -->|"4. Read P (N×N) + V"| O1["O in HBM"]
    end

    subgraph FLASH["FlashAttention: 1 Fused SRAM Kernel (Zero N×N HBM Writes)"]
        direction LR
        QKV2["Q, K, V (HBM)"] -->|"Stream Br×d, Bc×d tiles"| SRAM["On-Chip SRAM: QK^T -> Online Softmax -> PV"]
        SRAM -->|"Write O (N×d) & L (N) once"| O2["O, L in HBM"]
    end
```

Check the arithmetic intensity at $N = 8{,}192$ and $d = 128$ in BF16. The first GEMM ($QK^T$) executes $2 N^2 d$ FLOPs while reading $Q, K$ ($4Nd$ bytes) and writing $S$ ($2N^2$ bytes), giving $\frac{2N^2 d}{4Nd + 2N^2} = \frac{d}{1 + 2d/N} = 124.1$ FLOPs/byte. Even as $N \to \infty$, that ratio can never exceed $d = 128$: on an A100 (`153.0`) or H100 (`295.3`), the matmul itself turns bandwidth-bound just because it materializes $S$ to HBM. The value GEMM ($PV$) hits the exact same `124.1` ceiling.

Softmax is far worse. It reads $S$ ($2N^2$ bytes) and writes $P$ ($2N^2$ bytes) for $4N^2$ bytes total while running roughly 5 scalar ops per element (max, subtract, `exp`, sum, divide):

$$I_{\text{softmax}} = \frac{5 N^2 \text{ FLOPs}}{4 N^2 \text{ bytes}} = \mathbf{1.25\text{ FLOPs/byte}}$$

That is **0.42%** of H100 peak, **0.82%** of A100 peak, and **1.07%** of RTX 5090 peak. Add separate causal masking or dropout passes and you pile on another $4N^2$ bytes of HBM traffic. Overall HBM I/O scales as $\Theta(Nd + N^2)$, completely dominated by those four $N \times N$ sweeps.

Memory capacity scales just as badly. Take **Llama-3 8B** (`32` layers, `32` query heads, `8` KV heads, `head_dim = 128`). Even though GQA shrinks its inference KV cache by 4x (as worked out in [What Actually Changed Since 2017](/posts/modern-llm-architecture-rope-gqa-swiglu-moe/)), attention scores $S$ and probabilities $P$ still materialize once per *query* head ($H = 32$):

| Llama-3 8B ($H = 32$, BF16) | Standard $P$ (1 Layer) | Standard $S+P$ Peak (1 Layer) | Standard $P$ (32 Layers) | FlashAttention $L$ (FP32, 1 Layer) | Size Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $N = 8{,}192,\; B = 1$ | **4.0 GiB** | 8.0 GiB | 128.0 GiB | **1.0 MiB** | **4,096x** |
| $N = 8{,}192,\; B = 8$ | **32.0 GiB** | 64.0 GiB | 1,024.0 GiB | **8.0 MiB** | **4,096x** |
| $N = 16{,}384,\; B = 1$ | **16.0 GiB** | 32.0 GiB | **512.0 GiB** | **2.0 MiB** | **8,192x** |

At `8k` context and batch size `8`, $P$ alone takes `32.0 GiB` ($8 \times 32 \times 8{,}192^2 \times 2$ bytes) in a **single layer**, OOMing an entire RTX 5090 before weights, gradients, or the other 31 layers even load. At `16k` with $B = 1$, saving $P$ across all 32 layers consumes `512.0 GiB`, whereas FlashAttention saves only the FP32 log-sum-exp vector $L \in \mathbb{R}^{B \times H \times N}$: `2.0 MiB` per layer (`64 MiB` total, **8,192x smaller**).

## Tiling and Online Safe Softmax Without Approximation

Fusing elementwise ops is easy because every output depends only on local inputs. Attention resists naive fusion because safe softmax couples every column in a row:

$$\operatorname{softmax}(s)_k = \frac{e^{s_k - m}}{\sum_{r=1}^{N} e^{s_r - m}}, \qquad m = \max_{1 \le r \le N} s_r$$

Subtracting the row maximum $m$ is mandatory so `exp` never overflows ($e^{12} \gt 65{,}504$ in FP16; $e^{89}$ overflows FP32). Normally you need the global max $m$ and sum $\ell$ across all $N$ keys before multiplying by $V$. At $N = 16{,}384$, even $B_r = 64$ rows of $S$ need `2 MiB`, far larger than `99` to `228 KB` of SMEM.

FlashAttention (Dao et al., 2022, `arXiv:2205.14135`) builds on **online safe softmax** (Milakov & Gimelshein, 2018, `arXiv:1805.02867`) to tile both the softmax statistics and the output accumulator inside SRAM. Slice $Q$ into $T_r = \lceil N / B_r \rceil$ blocks of shape $B_r \times d$ and $K, V$ into $T_c = \lceil N / B_c \rceil$ blocks of shape $B_c \times d$. With SRAM capacity $M$ (in scalar elements), setting $B_c = \lceil M / (4d) \rceil$ and $B_r = \min(\lceil M / (4d) \rceil, d)$ keeps $Q_i, K_j, V_j, O_i$, and the local score tile $S_i^{(j)}$ on-chip simultaneously.

![FlashAttention-2 SRAM tiling loop keeping Q_i on-chip while streaming K_j and V_j](flashattention-tiling-loop.svg "FlashAttention-2 outer-Q / inner-KV SRAM tiling loop eliminates O(N^2) HBM roundtrips")

In the FlashAttention-2 outer-$Q$ loop, a thread block loads one query block $Q_i$, initializes FP32 accumulators $m_i^{(0)} = -\infty$, $\ell_i^{(0)} = 0$, and unnormalized $\tilde{O}_i^{(0)} = 0$, then iterates over $j = 1, \dots, T_c$:

$$\begin{aligned}
S_i^{(j)} &= \frac{1}{\sqrt{d}} Q_i K_j^T \\
m_i^{(j)} &= \max\!\left(m_i^{(j-1)},\; \operatorname{rowmax}\!\left(S_i^{(j)}\right)\right), \qquad \tilde{P}_i^{(j)} = \exp\!\left(S_i^{(j)} - m_i^{(j)}\right) \\
\ell_i^{(j)} &= e^{m_i^{(j-1)} - m_i^{(j)}} \ell_i^{(j-1)} + \operatorname{rowsum}\!\left(\tilde{P}_i^{(j)}\right) \\
\tilde{O}_i^{(j)} &= \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) \tilde{O}_i^{(j-1)} + \tilde{P}_i^{(j)} V_j
\end{aligned}$$

After scanning all $T_c$ key/value tiles, we normalize **once** and write $O_i$ and $L_i$ to HBM:

$$O_i = \operatorname{diag}\left(\ell_i^{(T_c)}\right)^{-1} \tilde{O}_i^{(T_c)}, \qquad L_i = m_i^{(T_c)} + \log \ell_i^{(T_c)}$$

Check two blocks ($j = 1, 2$) to see why this is **mathematically exact**. After block 1, $\tilde{O}^{(1)} = \sum_{k \in B_1} e^{s_k - m^{(1)}} v_k$. When block 2 updates the running max to $m^{(2)} = \max(m^{(1)}, \operatorname{rowmax}(S^{(2)}))$, multiplying $\tilde{O}^{(1)}$ by $e^{m^{(1)} - m^{(2)}}$ cancels the stale max cleanly:

$$e^{m^{(1)} - m^{(2)}} \sum_{k \in B_1} e^{s_k - m^{(1)}} v_k = \sum_{k \in B_1} e^{s_k - m^{(2)}} v_k$$

Adding block 2's terms yields the exact numerator under the true global max $m^{(2)}$, and $\ell^{(2)}$ telescopes identically. Dividing by $\ell^{(T_c)}$ at the end recovers exact softmax attention with zero approximation.

Now check the I/O math. Reading $Q$ and writing $O$ costs $4Nd$ bytes in BF16; streaming $K$ and $V$ once per $Q$-block ($T_r = N / B_r$ times) costs $\frac{4N^2 d}{B_r}$ bytes. Plugging in $B_r = \Theta(M / d)$ yields FlashAttention's HBM I/O complexity of $\Theta(N^2 d^2 M^{-1})$. Even with zero L2 reuse, dividing $4N^2 d$ forward FLOPs by $4N^2 d / B_r$ bytes pushes arithmetic intensity from `1.25` to $I_{\text{Flash}} \approx B_r$ (`128` FLOPs/byte for $B_r = 128$). When concurrent SMs hit a shared L2 cache (like the RTX 5090's `96 MB` L2) for $K_j$ and $V_j$, effective HBM intensity climbs toward $4N^2 d / (8Nd) = N / 2$, well past every GPU's ridge point.

You can check exactness with a ~35-line pure-PyTorch reference of the tiled forward pass:

```python
import math
import torch

def flash_attention_v2_ref(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,  # [B, H, N, D]
    block_r: int = 64, block_c: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, N, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.empty_like(q)
    lse = torch.empty((B, H, N), device=q.device, dtype=torch.float32)

    for i in range(0, N, block_r):
        q_i = q[:, :, i : i + block_r, :]
        br = q_i.shape[2]
        m_i = torch.full((B, H, br, 1), -torch.inf, device=q.device, dtype=torch.float32)
        l_i = torch.zeros((B, H, br, 1), device=q.device, dtype=torch.float32)
        o_i = torch.zeros((B, H, br, D), device=q.device, dtype=torch.float32)

        for j in range(0, N, block_c):
            k_j, v_j = k[:, :, j : j + block_c, :], v[:, :, j : j + block_c, :]
            s_ij = torch.matmul(q_i, k_j.transpose(-2, -1)).float() * scale
            m_new = torch.maximum(m_i, s_ij.amax(dim=-1, keepdim=True))
            alpha = torch.exp(m_i - m_new)
            p_tilde = torch.exp(s_ij - m_new)
            l_i = alpha * l_i + p_tilde.sum(dim=-1, keepdim=True)
            o_i = alpha * o_i + torch.matmul(p_tilde, v_j.float())
            m_i = m_new

        out[:, :, i : i + br, :] = (o_i / l_i).to(q.dtype)
        lse[:, :, i : i + br] = (m_i + torch.log(l_i)).squeeze(-1)
    return out, lse

torch.manual_seed(0)
q, k, v = [torch.randn(2, 4, 256, 64) for _ in range(3)]
out_flash, L = flash_attention_v2_ref(q, k, v)
out_naive = torch.matmul(torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(64), dim=-1), v)
assert torch.allclose(out_flash, out_naive, atol=1e-6, rtol=1e-5)
print("Max abs diff:", (out_flash - out_naive).abs().max().item())
```

Eager Python still dispatches separate kernels per tile, so this snippet is strictly for verifying the math. Real speed comes from compiling the exact same loop in CUDA or Triton so `q_i`, `s_ij`, `m_i`, `l_i`, and `o_i` stay resident in SRAM and registers.

## Recomputation in Backward: Doing More FLOPs to Go Faster

Saving $P \in \mathbb{R}^{B \times H \times N \times N}$ for autograd would erase our $O(N)$ memory win. Instead, FlashAttention saves only $Q, K, V, O$, and the FP32 log-sum-exp vector $L_i = m_i + \log \ell_i$. During backprop, each tile recomputes $S_{ij} = \frac{1}{\sqrt{d}} Q_i K_j^T$ on-chip and reconstructs exact probabilities in one vectorized op:

$$P_{ij} = \exp(S_{ij} - L_i) = \frac{\exp(S_{ij} - m_i)}{\ell_i}$$

For the softmax Jacobian $dS_{ij} = P_{ij}(dP_{ij} - \sum_k P_{ik} dP_{ik})$ with $dP = dO V^T$, substituting $dP_{ik} = dO_i \cdot V_k$ simplifies the row sum to $D_i = \operatorname{rowsum}(dO_i \odot O_i)$, precomputed once in $O(Nd)$ before the backward loop.

Standard backward runs **4 GEMMs** ($dV = P^T dO$, $dP = dO V^T$, $dQ = dS K / \sqrt{d}$, $dK = dS^T Q / \sqrt{d}$). Recomputing $S_{ij}$ adds a 5th GEMM (**+25%** backward matmul FLOPs, or **+16.7%** across forward + backward), yet FlashAttention backward runs **2x to 4x faster** in wall-clock time. When HBM bandwidth is the bottleneck, burning extra Tensor Core FLOPs to avoid reading $N \times N$ matrices from VRAM is an easy win.

## What Actually Changed in FlashAttention-2 and FlashAttention-3

FlashAttention-1 solved the HBM bottleneck, yet on an A100 it still topped out around 25% to 40% of peak Tensor Core throughput (~80 to 125 TFLOPS). Once memory traffic stopped dominating, work partitioning and non-matmul stalls took over.

### FlashAttention-2: Fixing Occupancy and Non-Matmul Overhead

Dao (2023, `arXiv:2307.08691`) pushed A100 utilization to **50% to 73% of peak** (~225 to 230 TFLOPS) through four kernel changes. First, **loop inversion** moved $Q_i$ to the outer loop and $K_j, V_j$ to the inner loop; FlashAttention-1 had $K, V$ outside, forcing it to read and rewrite $O_i$ to HBM on every inner iteration, whereas FlashAttention-2 writes $O_i$ exactly once. Second, **cutting non-matmul FP32 ops** matters because A100 scalar FP32 units deliver only `19.5 TFLOPS` versus `312 TFLOPS` on Tensor Cores (a **16x** gap), so deferring the $\ell_i^{-1}$ division until after the inner loop removes costly stalls.

Third, FlashAttention-1 parallelized thread blocks only over $(B, H)$: at long sequence lengths with $B = 1$ and $H = 32$, only 32 thread blocks ran on a 108-SM A100 or 170-SM RTX 5090. Parallelizing across $(B, H, T_r)$ fills every SM even at batch size 1. Fourth, inside each thread block, replacing `Split-K` warp partitioning with **Split-$Q$** lets each warp own disjoint rows of $Q_i$ and $O_i$ while sharing $K_j, V_j$ in SMEM, eliminating shared-memory inter-warp reductions completely.

Run FlashAttention-2 on an H100 (`sm_90`), however, and utilization drops right back to **~35%** (~330 to 350 TFLOPS out of `989.4`), because Ampere's synchronous warp-level `mma.sync` model leaves Hopper's asynchronous pipelines idle.

### FlashAttention-3: Async Hardware and FP8 on Hopper

Shah et al. (2024, `arXiv:2407.08608`) rewrote the kernel around Hopper (`sm_90`) hardware primitives. It uses the **Tensor Memory Accelerator (TMA)** for asynchronous bulk HBM-to-SMEM copies paired with warp-group asynchronous **`WGMMA`** instructions. Dedicated **producer warp groups** prefetch upcoming $K_j, V_j$ tiles into circular SMEM buffers while two **consumer warp groups** run in a **ping-pong schedule**: while one executes `WGMMA` on Tensor Cores, the other computes softmax `exp` on the Special Function Units (SFUs), hiding slow SFU latency completely behind GEMMs.

To take advantage of Hopper's `1,979 TFLOPS` FP8 Tensor Cores without accuracy collapse from channel-wise activation outliers, FlashAttention-3 combines block-wise FP8 (`E4M3`) with **incoherent processing**: multiplying $Q$ and $K$ by a randomized orthogonal Hadamard matrix $H$ before quantization. Because $H H^T = I$, the dot products remain exact ($(QH)(KH)^T = QK^T$) while outlier spikes spread evenly across all $d$ channels, cutting FP8 numerical error by **2.6x**. On H100 SXM5, FlashAttention-3 reaches **740 TFLOPS (~75% peak)** in FP16 and **~1.2 PFLOPS** in FP8.

One local-rig caveat: consumer Blackwell on the RTX 5090 (`sm_120`) does not implement Hopper's `sm_90` `WGMMA` instructions, so Hopper-specific FA3 binaries do not run there. Locally on an RTX 5090, your fastest production paths in PyTorch are FlashAttention-2 kernels compiled for Blackwell and NVIDIA's fused cuDNN attention backend.

## Using FlashAttention Properly in PyTorch 2.5+

PyTorch routes fused attention through `F.scaled_dot_product_attention` (SDPA). Skip the deprecated `torch.backends.cuda.sdp_kernel` wrapper and use `torch.nn.attention.sdpa_kernel`, which supports both `FLASH_ATTENTION` and PyTorch 2.5's `CUDNN_ATTENTION` backend alongside zero-copy `enable_gqa=True`:

```python
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

# Llama-3 8B layout: 32 query heads, 8 KV heads, head_dim=128
q = torch.randn(2, 32, 4096, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(2, 8, 4096, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn(2, 8, 4096, 128, device="cuda", dtype=torch.bfloat16)

# Fail loudly rather than silently falling back to O(N^2) MATH attention
with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION]):
    out = F.scaled_dot_product_attention(
        q, k, v,
        is_causal=True,
        enable_gqa=True,  # Zero-copy GQA: skips k.repeat_interleave(4, dim=1)
    )
```

Using `enable_gqa=True` avoids copying a 4x inflated KV tensor in VRAM before attention even starts, preserving the serving memory budget covered in [LLM Serving: Quantization, KV Caching, and Continuous Batching](/posts/understanding-llm-optimization/).

Without an explicit `sdpa_kernel` guard, default SDPA **silently falls back to `SDPBackend.MATH`**, materializing the full $O(N^2)$ matrix and causing unexpected OOMs. Four bugs trigger this regularly:

1. **Accidental FP32 tensors.** Fused backends require `float16` or `bfloat16`. Applying RoPE in FP32 and forgetting to cast `q, k` back to `bfloat16` forces the `MATH` fallback.
2. **Dense float `attn_mask` tensors.** PyTorch's FlashAttention backend handles `is_causal=True` natively without any mask tensor, but passing an explicit 4D additive float mask (sliding windows, packed documents, ALiBi) kicks you off FlashAttention. For arbitrary block-sparse masks without giving up SRAM fusion, use PyTorch 2.5+'s `torch.nn.attention.flex_attention`.
3. **Non-unit last-dimension stride (`stride(-1) != 1`).** Standard `.transpose(1, 2)` from `[B, N, H, D]` to `[B, H, N, D]` is safe because `D` keeps `stride(-1) == 1` (calling `.contiguous()` right after only wastes an HBM copy). Slicing or permuting `D` itself (e.g., `q[..., ::2]`) breaks vectorized 128-bit SRAM loads and drops back to `MATH`.
4. **Unsupported `head_dim`.** PyTorch's bundled FlashAttention-2 kernels expect `head_dim <= 256` (typically multiples of 8, best tuned at `64`, `128`, `256`). Unusual vision head sizes or unabsorbed wide latent heads miss the kernel dispatch checks.

## What to Profile on Your Own Runs

Start every throughput benchmark by running one training step with your attention block wrapped in `sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION])`. If a stray FP32 cast, float mask, or stride bug has been routing you to `MATH`, PyTorch will raise `RuntimeError: No available kernel` immediately instead of burning VRAM. Once fused dispatch is confirmed, ignore `nvidia-smi` utilization and compare achieved Tensor Core TFLOPS against DRAM bandwidth in `torch.profiler` or `ncu --set roofline` using your GPU's actual ridge point (`116.9` on RTX 5090, `153.0` on A100, `295.3` on H100). If DRAM bandwidth is still pegged while compute trails below 40%, the bottleneck has usually shifted to the unfused RMSNorm, RoPE, or SwiGLU kernels sitting right next to attention.

---

*This post is part of the [AI Guides series](/series/ai-guides/). To see how modern architectures pair with FlashAttention, read [What Actually Changed Since 2017](/posts/modern-llm-architecture-rope-gqa-swiglu-moe/) and [Mixed Precision Training: FP16 and BF16](/posts/mixed-precision-training/).*
