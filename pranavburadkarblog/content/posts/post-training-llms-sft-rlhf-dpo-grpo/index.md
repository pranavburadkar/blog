+++
date = '2026-11-25T10:30:00+05:30'
title = 'From Base Model to Reasoner: SFT, RLHF, DPO, and GRPO Explained'
description = 'How a base next-token predictor becomes an instruction-following or reasoning model, covering SFT prompt masking, PPO 4-model VRAM math, DPO implicit rewards and failure modes, and critic-free GRPO with verifiable rewards.'
tags = ['AI', 'LLMs', 'Post-Training', 'RLHF', 'DPO', 'GRPO']
categories = ['Technology']
series = ['AI Guides']
math = true
draft = false
+++

Prompt a raw pre-trained checkpoint like `Meta-Llama-3-8B` (the base weights, not `-Instruct`) with `"What is the capital of France?"` and you will rarely get `"Paris."` More often, it completes the quiz sheet: `"2. What is the capital of Germany? 3. What is the capital of Italy?"`.

That behavior is completely expected. Pre-training optimizes a single objective over trillions of tokens: predict the most likely continuation of a web document, and on the web a bare geography question usually sits inside a trivia list. Pre-training packs representations and world knowledge into the transformer weights (built from the RoPE, GQA, and SwiGLU blocks covered in [What Actually Changed Since 2017](/posts/modern-llm-architecture-rope-gqa-swiglu-moe/)). **Post-training** turns that document predictor into a model that follows instructions, declines bad requests, or works through multi-step math and code.

![Architectural schematic of branching trajectories converging through evaluation gates](post-training-hero.jpg)

Post-training evolved through four main methods, each introduced because the previous one hit either an optimization ceiling or a GPU memory wall.

```mermaid
flowchart TD
    BASE["Base Checkpoint (Next-Token Pre-Training)"] --> SFT["SFT (Chat Templates + Prompt Masking)"]
    SFT --> OFF["Offline Preference Optimization"]
    SFT --> ON["Online Reinforcement Learning"]
    BASE -. "R1-Zero (Direct Verifiable RL)" .-> GRPO
    OFF --> DPO["DPO / SimPO (Static Chosen vs. Rejected Pairs)"]
    ON --> PPO["PPO + RLHF (Reward Model + Learned Critic, 36N VRAM)"]
    ON --> GRPO["GRPO + RLVR (Group Advantage + Verifiers, 18N VRAM)"]
```

Let's break down the loss functions, static VRAM budgets, PyTorch code, and failure modes across SFT, PPO-RLHF, DPO, and GRPO.

---

## Supervised Fine-Tuning (SFT): Format Without Judgment

SFT keeps the exact cross-entropy loss from pre-training, but swaps web crawls for curated conversations serialized with role-delimiting control tokens. In Llama-3's chat template, a single exchange becomes:

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a concise engineering assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>

What is the capital of France?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

Paris.<|eot_id|>
```

When I wrote [How to Fine-Tune Llama 3 on Your Own Data](/posts/fine-tune-llama-3-lora/), `trl`'s `SFTTrainer` handled the label masking automatically. Once you write your own PyTorch loop, one indexing mistake ruins more SFT runs than bad learning rates.

### The Prompt-Masking Bug

If you clone `input_ids` straight into `labels`, cross-entropy backpropagates through the system prompt and user question. On a 1,500-token RAG prompt with a 60-token reply, 96% of your gradient signal goes toward predicting user inputs rather than assistant answers. The model wastes capacity memorizing boilerplate prompts and starts hallucinating fake `<|start_header_id|>user<|end_header_id|>` turns instead of stopping.

The fix is masking every prompt and padding token to `-100` so `F.cross_entropy(..., ignore_index=-100)` skips them. Watch the companion off-by-one trap: mask the assistant's trailing `<|eot_id|>` by accident, and the model answers properly before rambling until `max_new_tokens`.

```python
import torch
import torch.nn.functional as F

def sft_masked_loss(
    logits: torch.Tensor,         # [B, T, V]
    input_ids: torch.Tensor,      # [B, T] prompt + assistant + <|eot_id|>
    attention_mask: torch.Tensor, # [B, T] 1 for real tokens, 0 for right-padding
    prompt_lens: torch.Tensor,    # [B] exact prompt prefix lengths
) -> torch.Tensor:
    B, T, V = logits.shape
    labels = input_ids.clone()
    pos = torch.arange(T, device=input_ids.device).unsqueeze(0)  # [1, T]
    labels[(pos < prompt_lens.unsqueeze(1)) | (attention_mask == 0)] = -100

    shift_logits = logits[:, :-1, :].reshape(-1, V)  # [B * (T - 1), V]
    shift_labels = labels[:, 1:].reshape(-1)         # [B * (T - 1)]
    return F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
```

Verify the boundary index: if a prompt occupies indices `0 .. P - 1`, `shift_logits` at `P - 1` (the final header newline) pairs with `labels[:, P]`, the first assistant token. Every prompt token is ignored, while `<|eot_id|>` stays unmasked.

### Why SFT Hits a Ceiling

SFT optimizes negative log-likelihood on one gold completion per prompt:

$$\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{\lt t})$$

Pure behavioral cloning cannot rank mistakes. Every non-target token gets pushed down equally, whether it is a clean paraphrase or a fabricated API argument. Because SFT relies on teacher forcing (conditioning on gold prefixes $y_{\lt t}$), the model never samples its own flawed reasoning paths during training and never learns how to recover once it drifts off track.

---

## RLHF with PPO: Online Feedback and the 4-Model VRAM Tax

InstructGPT (Ouyang et al., 2022, `arXiv:2203.02155`) moved past behavioral cloning in two steps: train a neural **Reward Model** $r_\psi(x, y)$ on human pairwise comparisons $(x, y_w, y_l)$ via Bradley-Terry loss, then optimize the policy $\pi_\theta$ online with PPO (Schulman et al., 2017, `arXiv:1707.06347`):

$$\mathcal{L}_{\text{RM}}(\psi) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\!\left(r_\psi(x, y_w) - r_\psi(x, y_l)\right)\right]$$

During online RL, you cannot maximize $r_\psi(x, y)$ raw. Any neural reward model has blind spots, and an unconstrained policy will exploit them (reward hacking), generating verbose flattery or gibberish that scores high while destroying real quality. RLHF constrains $\pi_\theta$ toward a frozen SFT reference checkpoint $\pi_{\text{ref}}$ via a per-token KL penalty, adding the scalar reward only on the final token $T$:

$$R_t = -\beta \log \frac{\pi_\theta(y_t \mid x, y_{\lt t})}{\pi_{\text{ref}}(y_t \mid x, y_{\lt t})} + \mathbf{1}[t = T]\, r_\psi(x, y)$$

PPO updates $\pi_\theta$ with a clipped importance ratio $\rho_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{\lt t})}{\pi_{\theta_{\text{old}}}(y_t \mid x, y_{\lt t})}$ so policy steps stay bounded:

$$\mathcal{L}_{\text{PPO}}(\theta) = -\mathbb{E}_t\left[\min\!\left(\rho_t(\theta)\hat{A}_t,\; \text{clip}\!\left(\rho_t(\theta), 1 - \epsilon, 1 + \epsilon\right)\hat{A}_t\right)\right]$$

Computing per-token advantages $\hat{A}_t$ via Generalized Advantage Estimation (GAE) requires predicting expected future return from every prefix $(x, y_{\le t})$. In standard PPO-RLHF, that means training a fourth full-size LLM alongside the policy: a **Critic** (value network) $V_\phi$.

### Static Memory Arithmetic: 16N vs. 36N

Under standard mixed-precision training (BF16 compute with FP32 AdamW states, as detailed in [Mixed Precision Training](/posts/mixed-precision-training/)), each trainable parameter consumes **16 bytes**: 2 bytes BF16 weights + 2 bytes BF16 gradients + 4 bytes FP32 master weights + 8 bytes FP32 AdamW moments ($m_t, v_t$). A frozen inference-only model takes **2 bytes** per parameter (BF16 weights).

Full-parameter PPO keeps two trainable networks ($\pi_\theta, V_\phi$ at $16N$ each) and two frozen networks ($\pi_{\text{ref}}, r_\psi$ at $2N$ each) resident at once: $16N + 16N + 2N + 2N = 36N$ bytes. Plugging in Llama-3 8B ($N = 8.03\text{B}$) and 70B ($N = 70.6\text{B}$):

| Algorithm | Trainable ($16N$) | Frozen ($2N$) | Static VRAM | Llama-3 8B | Llama-3 70B |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **SFT** | $\pi_\theta$ | None | **$16N$** | ~128.5 GB | ~1,130 GB |
| **PPO / RLHF** | $\pi_\theta, V_\phi$ | $\pi_{\text{ref}}, r_\psi$ | **$36N$** | **~289 GB** | **~2,542 GB** |
| **DPO (Online Ref)** | $\pi_\theta$ | $\pi_{\text{ref}}$ | **$18N$** | ~144.5 GB | ~1,271 GB |
| **DPO (Precomputed) / SimPO** | $\pi_\theta$ | None | **$16N$** | ~128.5 GB | ~1,130 GB |
| **GRPO (Verifiable / RLVR)** | $\pi_\theta$ | $\pi_{\text{ref}}$ | **$18N$** | **~144.5 GB** | **~1,271 GB** |

![Static GPU VRAM comparison across SFT, PPO/RLHF, DPO, and GRPO](post-training-vram-comparison.svg "Static model + optimizer VRAM comparison across post-training algorithms (BF16 + FP32 AdamW)")

That `~289 GB` for 8B and `~2.54 TB` for 70B is strictly static model and optimizer state, before a single byte of activations or rollout KV cache. Beyond hardware cost, PPO is fragile to tune. The Critic's scalar head starts uncalibrated, so noisy early GAE advantages can wreck $\pi_\theta$ unless you carefully warm up $V_\phi$, normalize rewards, and balance actor, critic, and KL schedules across four coupled models.

---

## DPO: Closed-Form Preferences (and Where They Break)

Direct Preference Optimization (Rafailov et al., 2023, `arXiv:2305.18290`) eliminates both the explicit reward model and online PPO sampling with three lines of algebra. Start from the KL-constrained RLHF objective:

$$\max_{\pi} \; \mathbb{E}_{x,\, y \sim \pi(\cdot \mid x)}\big[r(x, y)\big] - \beta \, \mathbb{D}_{\text{KL}}\!\left(\pi(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\right)$$

For any fixed reward $r(x, y)$, the closed-form optimal policy is:

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right), \qquad Z(x) = \sum_{y} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$$

Rearranging expresses the reward directly in terms of the policy ratio plus the intractable partition function:

$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

Plug that into Bradley-Terry, $p(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$. Because $y_w$ and $y_l$ share the same prompt $x$, $\beta \log Z(x)$ cancels identically. Substituting $\pi_\theta$ yields the offline DPO loss:

$$\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

Writing the implicit reward as $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$, the gradient makes the update rule clear:

$$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta \, \mathbb{E}\Big[\sigma\!\left(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\right) \left(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\right)\Big]$$

It pushes $\log \pi_\theta(y_w \mid x)$ up and $\log \pi_\theta(y_l \mid x)$ down, weighted by how badly the policy currently misranks the pair. Static VRAM drops to $18N$, or $16N$ if you precompute reference log-probs once offline. Pair DPO with [LoRA](/posts/understanding-lora-fine-tuning/) on a single 32 GB GPU like an RTX 5090, and PEFT can share one quantized base model and toggle `disable_adapter()` for the reference pass.

Given response-only summed log-probs (prompt tokens masked to `-100`), the PyTorch loss is 14 lines:

```python
import torch
import torch.nn.functional as F

def dpo_loss(
    policy_chosen_logps: torch.Tensor,   # [B] sum of log pi_theta(y_w | x)
    policy_rejected_logps: torch.Tensor, # [B] sum of log pi_theta(y_l | x)
    ref_chosen_logps: torch.Tensor,      # [B] sum of log pi_ref(y_w | x), detached
    ref_rejected_logps: torch.Tensor,    # [B] sum of log pi_ref(y_l | x), detached
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
    return loss, chosen_rewards.detach().mean(), rejected_rewards.detach().mean()
```

### Three Real DPO Failure Modes

DPO works well for tone and chat formatting, but three failure modes show up quickly once you push it onto code, math, or longer training runs.

**Likelihood displacement** (Pal et al., 2024, `arXiv:2402.13228`; Razin et al., ICLR 2025, `arXiv:2410.08847`) is the nastiest trap. Because $\mathcal{L}_{\text{DPO}}$ only optimizes the *difference* between chosen and rejected log-probabilities, gradient steps often drag **both** $\log \pi_\theta(y_w \mid x)$ and $\log \pi_\theta(y_l \mid x)$ downward together. As long as $y_l$ drops faster than $y_w$, your reward margin grows and training accuracy hits 95%+ while generation quality falls apart into broken syntax. This hits hardest when $y_w$ and $y_l$ are nearly identical (such as two math proofs that diverge on step four). Always plot raw `policy_chosen_logps`; if it trends negative, add a small SFT anchor loss on $y_w$ or raise $\beta$.

**Off-policy distribution shift** (Xu et al., 2024, `arXiv:2404.10719`) sets in as soon as $\pi_\theta$ moves away from the checkpoint that produced the static preference pairs. The optimizer keeps penalizing stale mistakes from the old dataset and never sees the new failure modes $\pi_\theta$ generates on-policy. Iterative DPO mitigates this by regenerating pairs between rounds, which brings back rollout cost.

**Verbosity bias** comes from summing token log-probs over sequence length on datasets where human raters mildly prefer longer replies. **SimPO** (Meng et al., 2024, `arXiv:2405.14734`) addresses this by replacing summed log-ratios with length-normalized average log-probability, $\frac{\beta}{|y|} \sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{\lt t})$, plus a target margin $\gamma$, dropping $\pi_{\text{ref}}$ altogether ($16N$ VRAM).

---

## GRPO and Verifiable Rewards: Critic-Free Online RL

Offline pairs polish tone, but multi-step reasoning benefits far more from on-policy exploration: letting the model sample long derivations and reinforcing the trajectories that reach a provably right answer. **Group Relative Policy Optimization (GRPO)** from DeepSeekMath (Shao et al., 2024, `arXiv:2402.03300`) and DeepSeek-R1 (DeepSeek-AI, 2025, `arXiv:2501.12948`) brought online RL back without PPO's Critic network.

![GRPO group-relative advantage pipeline without a critic network](grpo-group-advantage.svg "GRPO eliminates the learned critic network by normalizing verifiable rewards across a sampled group of rollouts")

For each prompt $q$, GRPO samples a group of $G$ full rollouts $\{o_1, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$ (typically $G = 8\text{–}64$), scores each completion to get $\{r_1, \dots, r_G\}$, and standardizes across the group to produce a trajectory-level advantage shared by every token $t$ in $o_i$:

$$\hat{A}_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \varepsilon}$$

Dropping $V_\phi$ slices static memory in half relative to PPO when paired with deterministic verifiers (`18N` vs `36N`, dropping 8B from `~289 GB` to `~144.5 GB`; even with a frozen neural reward model, it stays at `20N`). GRPO also moves KL regularization *out* of the reward (so it cannot distort group standardization) and puts **Schulman's unbiased $k_3$ KL estimator** directly into the loss:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q,\, \{o_i\}_{i=1}^G}\!\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\left(\min\!\left(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\right) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})\right)\right]$$

where the token-level $k_3$ divergence estimator is:

$$\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,\lt t})}{\pi_\theta(o_{i,t} \mid q, o_{i,\lt t})} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,\lt t})}{\pi_\theta(o_{i,t} \mid q, o_{i,\lt t})} - 1 \ge 0$$

Because $e^u - u - 1 \ge 0$ for every real $u = \log(\pi_{\text{ref}} / \pi_\theta)$, $k_3$ is guaranteed non-negative token-by-token while staying unbiased and lower-variance than raw $\log(\pi_\theta / \pi_{\text{ref}})$.

### Deterministic Verifiers (RLVR) and Real Trade-Offs

GRPO is most effective when paired with **verifiable rewards (RLVR)**: deterministic CPU checkers like SymPy equivalence on final `\boxed{...}` math expressions, sandboxed compilers and unit-test suites for code, and regex format validators for `<think>...</think>` blocks. Verifiers take zero GPU VRAM and close off neural reward hacking (you cannot flatter `pytest` into passing, assuming the sandbox blocks tampering with tests).

In DeepSeek-R1-Zero, running GRPO + RLVR directly on a base checkpoint without SFT produced longer chains of thought, backtracking, and self-verification purely from optimizing binary correctness. Production R1 still added a small cold-start SFT stage beforehand to prevent language mixing and keep outputs readable.

The trade-off is dynamic compute: GRPO swaps Critic VRAM for **rollout decoding cost**. Generating $G = 16$ or $64$ multi-thousand-token completions per prompt puts heavy pressure on batched inference engines (vLLM, SGLang) and KV-cache throughput. Later analyses like Dr. GRPO (`arXiv:2503.20783`) also caught two subtle quirks in the normalization terms: dividing by $|o_i|$ slightly favors longer incorrect answers (diluting negative advantage), and dividing by $\text{std}(r)$ amplifies easy or hard prompts with tiny variance. Separately, any prompt where all $G$ rollouts tie yields $\hat{A}_i = 0$ and zero policy gradient.

In PyTorch, a single GRPO optimization step takes about 20 lines (keep log-probs in FP32 so `torch.exp` stays numerically safe):

```python
import torch

def grpo_step_loss(
    logps: torch.Tensor,     # [G, T] current policy log pi_theta(o_{i,t} | q, o_{i,<t})
    old_logps: torch.Tensor, # [G, T] rollout policy log pi_{theta_old}, detached
    ref_logps: torch.Tensor, # [G, T] frozen reference log pi_ref, detached
    rewards: torch.Tensor,   # [G] scalar verifier scores for the G rollouts
    mask: torch.Tensor,      # [G, T] 1.0 on completion tokens, 0.0 on prompt/padding
    eps: float = 0.2,
    beta: float = 0.04,
) -> torch.Tensor:
    advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)
    advantages = advantages.unsqueeze(-1)  # [G, 1]

    ratio = torch.exp(logps - old_logps)   # [G, T]
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * advantages
    policy_obj = torch.minimum(surr1, surr2)

    log_ref_ratio = ref_logps - logps
    kl = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0  # non-negative k3 KL

    per_token_loss = -(policy_obj - beta * kl) * mask
    seq_loss = per_token_loss.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
    return seq_loss.mean()
```

---

## Picking the Right Post-Training Stage

Pick the algorithm based on the feedback signal you can reliably generate, rather than chasing whichever paper is trending on arXiv:

| Stage | Best Fit | Feedback Signal | Static VRAM (8B / 70B) | Bottleneck | Watch Out For |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **SFT** | Chat format, tool schemas, JSON, domain style | Gold demonstrations | ~128.5 GB / ~1,130 GB (`16N`) | Curated data quality | Unmasked prompts or masked `<\|eot_id\|>` |
| **DPO / SimPO** | Tone, brevity, refusal style on modest GPUs | Offline chosen/rejected pairs | ~144.5 GB / ~1,271 GB (`18N`/`16N`) | Pair freshness & margin | Likelihood displacement & verbosity |
| **PPO + RLHF** | Subjective open-ended chat at lab scale | Neural Reward Model $r_\psi$ | ~289 GB / ~2,542 GB (`36N`) | 4-model orchestration | Critic instability & reward hacking |
| **GRPO + RLVR** | Math, code, SQL, verifiable reasoning | Deterministic CPU checkers | ~144.5 GB / ~1,271 GB (`18N`) | Rollout decoding ($G$ traces) | Zero-variance groups & length drift |

Wire three sanity checks into step zero before launching a multi-hour run. For SFT, decode the batch-0 tokens where `labels != -100` and verify by eye that the slice starts on the first assistant token and ends with `<|eot_id|>`. When running DPO, plot raw `policy_chosen_logps` alongside reward accuracy so likelihood displacement cannot hide behind a 95% margin curve. And for GRPO, log the share of prompts where `rewards.std() == 0` next to mean completion length; if half your groups tie every batch, your prompt difficulty is out of range and you are spending rollout compute on zero-gradient updates.

---

*This post is part of the [AI Guides series](/series/ai-guides/). For the architecture and precision stack beneath these stages, read [What Actually Changed Since 2017](/posts/modern-llm-architecture-rope-gqa-swiglu-moe/), [A Simple Guide to LoRA](/posts/understanding-lora-fine-tuning/), and [Mixed Precision Training](/posts/mixed-precision-training/).*
