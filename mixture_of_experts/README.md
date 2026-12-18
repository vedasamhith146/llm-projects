# Mixture of Experts (MoE) From Scratch: Break It, Watch It Fail, Derive Why, Fix It

> *“I don't believe an LLM paper until I build it from scratch, break every mechanism on purpose, and watch the plots confess.”*

This is not a clean, copy-pasted toy MoE implementation. It is a complete, **8-stage empirical lab notebook** (`moe_lab.py`) built from scratch in PyTorch on a single **6 GB NVIDIA RTX 4050 Laptop GPU**—fusing **Stanford CS336 (Spring 2026, Lectures 1–4)** and **Ahmad Osman's LLM Engineering Projects (P17 & P18)**.

Every architectural comparison is strictly **iso-active-FLOP** (`~15.5M` active parameters, `~762G` training FLOPs/step). Every failure mode is triggered on purpose, diagnosed down to the exact gradient path, and then fixed—moving all the way from a **2021 Switch Transformer** to a **2025/2026 DeepSeek-V3 MoE** (fine-grained experts + shared expert + aux-loss-free bias balancing).

---

## TL;DR — Master Iso-Active-FLOP Scoreboard

All headline models below run the **exact same active FFN width (`d_ff_active = 512`)**, **exact same active compute (`~762G` FLOPs/step)**, **exact same `9.48M`-token mixed Prose + Code dataset**, and **exact same 2,000-step cosine schedule**:

| Stage | Model | Total Params | Active Params | Step FLOPs | Final `val_loss` | Perplexity ($e^{\text{loss}}$) | `aux_loss` | Final `CV` | Outcome |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `Dense (d_ff=512)` | `15.50M` | `15.50M` | `761.93G` | `2.2237` | `9.24` | `0.0000` | — | Clean baseline |
| **3** | `8×2 MoE (Forced E0)` | `20.23M` | `15.51M` | `762.34G` | `2.2718` | `9.70` | `0.0000` | — | Worst collapse floor |
| **3** | `8×2 MoE (No Balance)` | `20.23M` | `15.51M` | `762.34G` | `2.2241` | `9.25` | `0.0000` | `1.010` | 30% more params, **0 gain** |
| **3** | `8×2 MoE (Rigged +2.0, NoBal)` | `20.23M` | `15.51M` | `762.34G` | `2.2019` | `9.04` | `0.0000` | `1.300` | **4 experts completely dead** (`0%`) |
| **4** | `2×1 MoE (Switch Aux)`\* | `17.08M` | `15.50M` | `762.03G` | `2.2616` | `9.60` | `~0.04` | low | Caught the `top_k=1` norm trap! |
| **4** | `8×2 MoE (Switch Aux + Z)` | `20.23M` | `15.51M` | `762.34G` | `2.2040` | `9.06` | `0.0402` | `0.098` | Beats Dense at equal FLOPs |
| **4** | `8×2 MoE (Rigged → Rescued)` | `20.23M` | `15.51M` | `762.34G` | `2.1950` | `8.98` | `~0.04` | `0.100` | **CV crashed `1.30 → 0.10`** |
| **7** | **`16+1 DeepSeek Aux-Free`** | **`20.63M`** | **`15.52M`** | **`762.74G`** | **`2.1407`** | **`8.51`** | **`0.0000`** | **`0.075`** | Crushes `8×2` at **same total params** |
| **7** | **`32+1 DeepSeek Aux-Free`** | **`26.94M`** | **`15.53M`** | **`763.54G`** | **`2.0860`** | **`8.05`** | **`0.0000`** | **`0.170`** | **-13% perplexity at equal FLOPs!** |

*\*The `2×1` loss (`2.2616`) turned into one of the best debugging discoveries of this entire build—explained in full in Stage 4 below.*

---

## Stages 0–2: Experimental Rigor, Dataset Design & FLOP Accounting

Before touching a single expert, I built the harness so **every** claim later could be verified rather than guessed:

### 1. Why a 50/50 Mixed-Domain Dataset? (`Stage 0`)
A single-domain corpus makes it hard to tell whether experts specialize by **topic** or by **surface token syntax**. I mixed two sharply different distributions at the document level (`random.Random(42)` shuffle, strict **95% train / 5% val split at document boundaries** so no document ever leaks across splits):
- **50% English Prose:** `roneneldan/TinyStories` (`text`)
- **50% Python Code:** `Nan-Do/code-search-net-python` (`code`)
- **Tokenizer:** `tiktoken` GPT-2 BPE + `<|endoftext|>` (`50256`), padded to `vocab_size = 50,304` (multiple of 64 for Tensor Core alignment)
- **Final binary datasets:** `data/train.bin` (`9,480,242` tokens, `uint16` memmap) and `data/val.bin` (`521,517` tokens)
- **Diagnostic Probe (`data/probe.pt`):** 3 parallel 1D tensors over the first `50,799` validation tokens storing `(token_id, domain_id, surface_category)`:
  - `domains`: `0 = Prose`, `1 = Code`
  - `cats`: `[Space: 14,688 | Punct: 9,193 | Digit: 452 | PyKW: 2,408 | Word: 24,058]`
- **`data_frac` hook in `get_batch()`:** `max_idx = int(len(arr) * data_frac) - T - 1`—wired in Stage 0 specifically so Stage 8 could test small-data overfitting (`data_frac = 0.05`) without touching the dataloader.

### 2. Modern Backbone (`Stage 1`) & Iso-Active-FLOP Verification (`Stage 2`)
- **Architecture (`MiniLM`):** 4 Pre-RMSNorm layers, `d_model = 256`, `n_head = 4`, `block_size = 256`, half-split `RoPE` ($\theta = 10000$), Flash/SDPA `CausalSelfAttention`, bias-free `SwiGLU` FFN, tied `wte`/`lm_head`, and residual projection scaling $\sigma = 0.02 / \sqrt{2 \cdot n_{\text{layer}}}$ to stop residual stream variance from growing linearly with depth.
- **Precision & Optimizer:** `torch.amp.autocast("cuda", dtype=torch.bfloat16)` with **FP32 router (`autocast(enabled=False)`)**, AdamW (`lr=1e-3`, $\beta=(0.9, 0.95)$, weight decay `0.1` only on `dim >= 2` tensors), 100-step warmup + cosine decay, grad clip `1.0`.
- **FLOP Accounting (CS336 Lecture 2):** Every matmul parameter costs $2$ FLOPs in forward (1 multiply + 1 add) and $4$ FLOPs in backward ($2$ for input grad + $2$ for weight grad) $\Rightarrow 6 \cdot P_{\text{active}} \cdot B \cdot T$ FLOPs/step.
- **Hardware lesson learned early:** `pip install torch` on Windows silently installed a CPU-only wheel (`1,184 tok/s`). Switching to the CUDA 12.8 wheel on the RTX 4050 jumped training to **`~23,400 tok/s` (~20× speedup)**.

---

## Stage 3: Breaking MoE on Purpose — Expert Collapse

A common trap when debugging an MoE layer is running one random forward pass and seeing balanced counts (`CV = 0.164`, `entropy = 1.954` vs max $\ln(8) = 2.079$) and assuming routing works. **Untrained routing looks deceptively balanced!**

Once training starts **without load balancing** (`aux_loss = 0`), a rich-get-richer feedback loop kicks in: whichever expert happens to get slightly better early gradients receives more tokens → learns faster → wins even more tokens → starves the other experts to death.

![Stage 3 Failure Gallery: MoE Expert Collapse Without Load Balancing](plots/01_expert_collapse.png)

Look at the **actual last-layer routed slot counts** (out of `16,384` total slots; fair share = `2,048` per expert):
- **`03a_moe8x2_nobalance` (`CV = 1.01`, `val = 2.2241`):**
  `[16, 299, 6759, 2969, 511, 521, 3854, 1455]`
  Expert 2 hoarded **6,759 slots (`>41%`)** while Expert 0 starved down to **16 slots (`<0.1%`)**. Despite carrying **30% more total parameters** than Dense (`20.23M` vs `15.50M`), it achieved **zero improvement** over Dense (`2.2241` vs `2.2237`)!
- **`03b_moe8x2_rigged_nobalance` (`init_b[0] = +2.0`, `CV = 1.30`, `val = 2.2019`):**
  `[8178, 186, 5816, 1, 1, 1, 0, 2201]`
  Expert 0 hit **`8,178 / 8,192` tokens (`99.8%` of every token in the batch = `50.0%` theoretical max for `top_k = 2`)**, and **Experts 3, 4, 5, and 6 literally died** (`[1, 1, 1, 0]`)!
- **`03c_moe8x2_forced_e0` (`val = 2.2718`):**
  Forcing every token through one `d_ff = 256` expert drops capacity below Dense (`d_ff = 512`), losing by `+0.048` nats.

---

## Stage 4: Fixing Collapse (Switch Aux Loss + Router Z-Loss) & Two Live Discoveries

To fix collapse, I added the two classic CS336 Lecture 4 penalties to `MoELayer.forward`:

$$\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i \cdot P_i, \qquad \mathcal{L}_z = \alpha_z \cdot \frac{1}{T} \sum_{t} \left(\log \sum_{i=1}^{N} e^{z_{t,i}}\right)^2$$

### Why $\sum f_i P_i$ Works (and Why `P_i` MUST Be Full Pre-TopK Softmax)
- You cannot backprop through `f_i = counts / (N_tok * top_k)` because `topk` + `bincount` is discrete (zero gradient).
- You also cannot use `P_i` alone without `f_i`, because nearly uniform probabilities like `[0.26, 0.25, 0.25, 0.24]` still send 100% of `top_k=1` tokens to Expert 0.
- Multiplying non-differentiable `f_i` (actual discrete load) by differentiable `P_i` (mean **full pre-TopK** softmax probability) acts like a load-weighted tax on `P_i`. The exact gradient w.r.t. logit $z_k$ is $p_k(f_k - \bar{f})$:
  - Overloaded expert ($f_k > \bar{f}$) $\Rightarrow$ **positive gradient** $\Rightarrow$ gradient descent pushes $z_k$ **DOWN**.
  - Dead/underloaded expert ($f_k < \bar{f}$) $\Rightarrow$ **negative gradient** $\Rightarrow$ gradient descent pushes $z_k$ **UP**—which **only works because dead experts' logits still sit inside the full pre-TopK softmax denominator**! If you computed `P_i` from post-TopK weights, dead experts would receive zero gradient forever.
- Unit assertions (`test_stage_4`) verified exact values before training: `Uniform aux = 0.0100`, `Collapsed aux = 0.0800 (8× penalty)`, and `grad[:, 0] > 0`.

![Stage 4: Switch Aux Loss Rescues Collapse & Beats Dense at Equal Active FLOPs](plots/02_p17_dense_vs_top1_top2.png)

### Result: Complete Rescue of the Rigged Monopoly
- **`04c_moe8x2_rigged_recovered`** started with the exact same `+2.0` rigged Expert 0 bias (`CV = 1.28`, `entropy = 1.64`), and within 200 steps Switch Aux Loss **crashed `CV` from `1.30 → 0.10` (13× drop!)**, lifted entropy back to `~1.70`, and restored last-layer counts from `[8178, 186, 5816, 1, 1, 1, 0, 2201]` to **`[2234, 2114, 2045, 1709, 2246, 1690, 2084, 2262]`**—beating Dense (`2.1950` vs `2.2237`)!

---

### Live Discovery #1 — Why `MoE 2×1` (`2.2616`) Lost to Dense (`2.2237`)!
Look at the green curve in Panel A above: `MoE 2×1 (top_k=1)` lost to Dense (`2.2616` vs `2.2237`), almost as bad as `Forced-E0` (`2.2718`). Why?

Because my initial `MoELayer` normalized Top-K weights unconditionally:
```python
weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True)
```
When **`top_k == 1`**, `topk_vals` has only **1** scalar ($p_0$), so:
$$w_0 = \frac{p_0}{p_0} = 1 \quad \Longrightarrow \quad \frac{\partial w_0}{\partial p_0} = \mathbf{0}$$

Look at the 3 parallel paths leaving Attention inside a Transformer block:
```text
                ┌──► [Router ─► softmax ─► w_0 = p_0/p_0 = 1.0] ──X (CUT for ce_loss!)──┐
x (from         │                                                                       ├──► y = w_0 * E_0(x) ─► (+) ─► out
Attention) ─────┼──► [Expert 0: E_0(x)] ─────────────────────────► (ALIVE highway!) ────┘                        ▲
                │                                                                                                │
                └────────────────── [Residual skip: x + moe_out] ──► (ALIVE highway!) ───────────────────────────┘
```
- **Attention, Embeddings, and both Experts still trained normally** (via Paths 2 & 3).
- **ONLY `router.weight` was cut off from `ce_loss`!** The *only* loss touching `router.weight` was `aux_loss` (which has a direct wire to `probs` and knows nothing about English vs Python—only *"split 50/50!"*).
- So each `512`-wide expert blindly trained on only **half the data (`8.2M` mixed tokens)** with no smart routing, naturally losing to a Dense `512` FFN trained on **100% of the data (`16.4M` tokens)**!
- **The Switch Transformer fix (patched in Stage 5):** Only renormalize when `top_k > 1`; for `top_k == 1`, keep raw `weights = topk_vals` so $\frac{\partial w_0}{\partial p_0} = 1 \neq 0$.

---

### Live Discovery #2 — *"Wait: If the Router Already Runs in FP32, Isn't Router Z-Loss Useless?"*
I challenged this directly during Stage 4. Since `autocast(enabled=False)` already keeps router softmax in FP32, why add Z-Loss?

I ran a controlled 500-step high-LR (`3e-3`) A/B test where **both models used FP32 routers** and the **only** difference was `z_alpha = 0.0` vs `1e-3`:

| Step | `04d_highlr_noz` (`z=0`) Val / Entropy | `04e_highlr_zloss` (`z=1e-3`) Val / Entropy | Winner |
| :---: | :---: | :---: | :--- |
| `100` | `4.2717` / `1.490` | **`4.2006`** / `1.755` | **Z-Loss** (`-0.071`) |
| `200` | `3.6330` / `1.098` | **`3.6014`** / `1.556` | **Z-Loss** (`-0.032`) |
| `300` | `3.2948` / `0.932` | **`3.2702`** / `1.510` | **Z-Loss** (`-0.025`) |
| `400` | `3.0933` / `0.915` | **`3.0712`** / `1.484` | **Z-Loss** (`-0.022`) |
| `500` | `2.9753` / **`0.878`** | **`2.9531`** / **`1.494`** | **Z-Loss** (`-0.022`, **5/5!**) |

**Why Z-Loss STILL mattered even in FP32:**
1. Upstream `x` still arrives from `bf16` Attention/RMSNorm—large `W_router` weights amplify `bf16` rounding noise.
2. Softmax saturation happens in FP32 too! Without Z-Loss, logits drifted large and crashed router entropy all the way down to **`0.878`** (hyper-confident premature lock-in), whereas Z-Loss kept entropy healthy at **`1.494`** and won **5 out of 5 checkpoints**—reproducing the exact **ST-MoE (Zoph et al., 2022)** finding.

---

## Stage 5: Expert Capacity Factor & Token Dropping

In real multi-GPU / TPU MoE training, batched matrix multiplications require rectangular `(num_experts, capacity, d_model)` tensors, and uneven expert loads cause **straggler GPUs** or **OOM crashes**. Traditional MoEs cap every expert at:

$$\text{capacity} = \left\lceil \text{CF} \times \frac{N_{\text{tok}} \times \text{top\_k}}{N_{\text{experts}}} \right\rceil$$

Overflow tokens are **dropped** (skipping the expert and passing through via the residual connection `x + 0 = x`). I swept `CF ∈ [0.5, 0.75, 1.0, 1.25, None]` for 1,000 steps each (identical cosine schedules, Switch Aux ON):

![Stage 5: How Token Dropping Hurts Quality & Where CF=1.25 Hits the Sweet Spot](plots/03_capacity_drop_vs_loss.png)

| Capacity Factor (`CF`) | Token Drop Rate | Final Val Loss (1k steps) | Penalty vs Dropless |
| :---: | :---: | :---: | :---: |
| **`0.5`** | **`50.0%`** | `2.6438` | `+0.226` (severe) |
| **`0.75`** | **`25.1%`** | `2.5800` | `+0.162` (heavy) |
| **`1.0`** | **`3.0%`** | `2.4670` | `+0.049` (still hurts!) |
| **`1.25`** | **`0.0%`** | **`2.4155`** | **`~0.000` (sweet spot!)** |
| **`None` (Dropless)** | **`0.0%`** | **`2.4179`** | baseline |

### Key Takeaways
1. **Even `3.0%` token dropping (`CF = 1.0`) costs `+0.05` nats!** Because static slicing (`tok_idx[:capacity]`) systematically drops tokens later in the sequence and missed expert updates compound across 4 layers.
2. **`CF = 1.25` hits the exact Switch/ST-MoE elbow:** Just 25% buffer slack absorbs all Switch Aux load jitter (`0.0%` dropped), overlapping the Dropless curve completely (`2.4155` vs `2.4179`).
3. **Graceful degradation under `50%` dropping:** Even when half of all expert slots vanish (`CF = 0.5`), the residual skip connection keeps the model functional (`2.64`) instead of exploding.

---

## Stage 6: X-Raying What Experts Actually Learned (Specialization Heatmap)

Loading the trained `04b_moe8x2_switch.pt` checkpoint and running `50,688` labeled tokens from `data/probe.pt` (`198` sequences, zero training) reveals **how experts actually partition the world** across all 4 layers.

*(Reading guide: Every row sums to `100%`, so uniform/no-preference = **`12.5%`**. Because `top_k = 2` picks 2 distinct experts per token, **`50%` is the theoretical maximum** for any single cell—multiply any box by `2` to get the % of tokens in that category routed to that expert!)*

![Stage 6: Expert Specialization Heatmap](plots/04_specialization_heatmap.png)

### Quantitative Specialization Strength (`MAD` = Mean `|Share - 12.5%|`)

| Layer | Macro Domain (`Prose / Code`) MAD | Surface Syntax (`Space/Punct/Digit/PyKW/Word`) MAD | Dominant Behavior |
| :---: | :---: | :---: | :--- |
| **Layer 0** | `3.54%` (nearly flat) | **`10.58%`** (**3.0× sharper!**) | Pure surface-syntax router |
| **Layer 1** | `3.76%` | **`9.52%`** (**2.5× sharper**) | Still syntax-dominated |
| **Layer 2** | `5.47%` | **`8.63%`** | Domain split emerging |
| **Layer 3** | **`8.32%`** (**2.4× jump!**) | **`9.18%`** | Context-aware Domain **+** Syntax |

### Forensic Category-by-Category Findings
1. **Depth shifts routing from Token Identity $\to$ Contextual Meaning (Mixtral nuance!):**
   - In **Layer 0**, the model has not run self-attention yet, so it routes almost purely by character/symbol type (`Domain MAD = 3.54%` vs `Syntax MAD = 10.58%`).
   - By **Layer 3**, after 3 layers of Attention mix context, two clear teams crystallize (`Domain MAD = 8.32%`):
     - **Prose Team (Experts `0, 1, 6`):** Handle **`69%` of Prose** (`25% + 20% + 24%`) and only **`8%` of Code** (`' the'`, `' and'`, `' was'`, `' She'`, `' said'`, `' her'`).
     - **Code Team (Experts `3, 4, 5, 7`):** Handle **`83%` of Code** (`20% + 21% + 21% + 21%`) and only **`17%` of Prose** (`'_'`, `'('`, `')'`, `' ='`, `':'`, `'['`, `' if'`, `' #'`).
2. **Token frequency controls how sharp specialization can get:**
   - **`Digit` (`<1%` of tokens):** Hits **`45% → 50% → 47% → 50%`** peak across all 4 layers—meaning **90%–100% of every digit funnels into ONE dedicated Number Expert per layer!** Because digits are rare, 100% lock-in barely moves load balance `f_i`.
   - **`Space` (`~29%` of tokens):** Tightly siloed into **exactly 2 Code-leaning experts per layer** (`63%–86%` share: `L0: E2/E5 = 86%`, `L3: E3/E7 = 74%`), because standalone whitespace tokens in GPT-2 BPE are overwhelmingly Python indentation.
   - **`Punct` (`~18%` of tokens):** Lumped together in Layer 0 (`E1/E6 = 75%`), then **splits cleanly by language** in Layers 2–3 (Python syntax `_ ( ) = : [` to Code Experts `E4/E5` vs English `. ,` to Prose Expert `E0`).
   - **`PyKW` (`~4.7%` of tokens):** Looks *more* spread out in Layer 3 (`E0: 20%, E1: 18%, E4: 21%, E7: 16%`) because half of Python's `keyword.kwlist` (`and, in, is, for, with, not, if`) are also common English words—Attention disambiguates English `'and'/'in'` (Prose `E0/E1`) from Python `'if'/'def'` (Code `E4/E7`)!
   - **`Word` (`~47%` of tokens):** Always the flattest row (`max 20–24%`) because Switch Aux Loss physically prevents dumping 47% of the corpus into 1–2 experts.
3. **Why Stage 6 motivates Stage 7:** Dedicating **2 out of 8 routed experts (25% of routed capacity!)** at every layer just to process universal whitespace/glue tokens is wasteful—enter **Shared Experts**.

---

## Stage 7: Modern Frontier MoE — DeepSeek-V3 Style

Stage 7 upgrades 2021 Switch MoE with the **3 core DeepSeek-V2 / DeepSeek-V3 innovations** while holding active compute constant at **`d_ff_active = (1 shared + 3 routed) × 128 = 512` (`~15.5M` active params)**:

1. **Always-On Shared Expert (`num_shared = 1`):** $\text{out}(x) = E_{\text{shared}}(x) + \sum_{i \in \text{TopK}} w_i E_i(x)$ absorbs universal glue/syntax.
2. **Fine-Grained Experts (`16+1` and `32+1`, `d_ff_expert = 128`, `top_k = 3`):** Expands combinatorial routing from $\binom{8}{2} = 28$ combinations to $\binom{16}{3} = 560$ (**20×**) and $\binom{32}{3} = 4,960$ (**177×**).
3. **Aux-Loss-Free Balancing (`aux_loss = 0.0`):** Eliminates gradient interference between `ce_loss` and `aux_loss` completely. Top-K indices are chosen with a non-gradient bias (`probs + expert_bias`), **weights are still gathered from unbiased `probs`**, and after each training step:
   $$b_i \leftarrow b_i + \gamma \cdot \text{sign}(\text{avg\_load} - \text{counts}_i), \quad \gamma = 10^{-3}$$

![Stage 7: DeepSeek-V3 MoE vs Switch vs Dense](plots/05_quality_per_active_flop.png)

### The 3 Headline Proofs
1. **The Vertical Cliff in Panel C (Same Total Params AND Same Active FLOPs!):**
   `8×2 Switch` (`20.23M` total, `val = 2.2040`) vs **`16+1 DeepSeek` (`20.63M` total, `val = 2.1407`)**—virtually identical parameter count and compute, yet **DeepSeek crushed Switch by `-0.063` nats**!
2. **Aux-Loss-Free Thermostat Beats Switch Aux Loss (Panel B):**
   Starting from `CV = 0.64–1.08`, DeepSeek's `±0.001` bias thermostat drove imbalance below `0.20` with **`aux_loss = 0.0000`**, and `16+1` finished at **`CV = 0.075`**—even tighter than Switch Aux (`0.098`)!
3. **Sparse Scaling at Free Active Compute:**
   Scaling to `32+1` (`26.94M` total, still `15.53M` active) reached **`val = 2.0860` (`PPL 8.05` vs Dense `9.24` = `-13%` perplexity at identical FLOPs/token)**.

---

## Stage 8: The Failure Gallery — Where MoE Breaks Down

After proving MoE dominates under ideal conditions, I deliberately broke it in **3 real-world regimes** (Osman P18 Break Suite):

![Stage 8 Failure Gallery: Where MoE Breaks](plots/06_p18_break_gallery.png)

### Break 1 — Batch-Size Sensitivity (`B = 2, 4, 16, 32`)
| Batch Size (`B`) | Tokens / Step | Throughput (`tok/s`) | Mean Load `CV` (`h[1:]`) |
| :---: | :---: | :---: | :---: |
| `B = 2` | `512` | `7,804 tok/s` | **`0.596`** (very noisy) |
| `B = 4` | `1,024` | `12,965 tok/s` | `0.469` |
| **`B = 16`** | `4,096` | **`26,225 tok/s` (peak!)** | `0.259` |
| `B = 32` | `8,192` | `10,350 tok/s` *(VRAM spill)* | **`0.189`** (smoothest) |

- **Load Balance:** Pure Law of Large Numbers—`CV` improved **`3.15×`** (`0.596 → 0.189`) as batches mixed enough Prose + Code sequences to smooth out counts.
- **Hardware Discovery on a 6 GB Laptop GPU:** Throughput climbed `3.4×` from `B = 2 → 16` (`7.8k → 26.2k tok/s`), then dropped at `B = 32` (`10.3k`) because FP32 cross-entropy logits `(8192, 50304)` + activations pushed past 6 GB dedicated VRAM into Windows WDDM shared system RAM / thermal throttling. **`B = 16` is the true RTX 4050 hardware sweet spot.**

### Break 2 — Small-Data Overfitting (`data_frac = 0.05` = `474K` tokens, ~17 epochs)
| Model | Total Params | Final `train_loss` | Final `val_loss` | Overfitting Gap (`val - train`) |
| :--- | :---: | :---: | :---: | :---: |
| `Dense (512)` | `15.5M` | `1.2830` | `3.9531` | `+2.6701` |
| `32+1 DeepSeek MoE` | `26.9M` | **`0.8803`** | `3.6219` | **`+2.7416`** |

- Both models catastrophically overfit past step `400` (classic "scissors" U-curve: `val` climbs from `~3.1 → 3.6–3.95` while `train` dives toward `0.88`).
- **The honest nuance:** `32+1 MoE` memorized training data **`0.40` nats deeper** (`0.880` vs `1.283`) and opened a **wider generalization gap (`+2.74` vs `+2.67`)**, *yet* its absolute `val_loss` (`3.622`) still stayed below Dense (`3.953`) because each sparse expert only receives updates on `3/32 ≈ 9.4%` of tokens per step—acting like implicit structured dropout compared to Dense updating 100% of weights on every repeated sequence.

### Break 3 — Token-Level vs Sequence-Level Routing (`routing_mode = "sequence"`)
| Routing Mode | Final `val_loss` (1k steps) | Mean Load `CV` |
| :--- | :---: | :---: |
| `Token-Level` (each token picks Top-2) | **`2.4179`** | **`0.147`** |
| `Sequence-Level` (`x.mean(dim=1)` → 1 pair per sequence) | **`2.5556`** (**`+0.138` worse!**) | **`0.617`** (**`4.2×` worse!**) |

- **Total knockout on both axes:** Forcing all 256 tokens of a sequence into the same 2 experts **destroys Stage 6's per-token syntax specialization** (`+0.138` nats—almost as bad as dropping 25% of all tokens in Stage 5!) AND reduces `8,192` token balancing decisions to just `32` chunky sequence votes, exploding load imbalance **`4.2×` (`CV: 0.147 → 0.617`)**.

---

## Mental Models & Traps I Clarified Along the Way

These were the hardest conceptual "wait—why?" moments that only became crystal clear by reading the actual tensors and breaking the code:

1. **The Router sits *beside* the Experts, NOT *in series in front* of them:** `self.router(x_flat)` outputs only 8 scalar scores; the original untouched 256-dim `x_flat` goes directly into `self.experts[e](x_flat[tok_idx])`, and the router's scalar `w` multiplies `e_out` at the exit. That's why cutting `dw/dp = 0` in `top_k=1` only blinded `router.weight` while Attention & Experts kept training normally.
2. **Pre-TopK softmax is what revives dead experts:** Dead experts have `f_i = 0`, but their logits sit inside the full pre-TopK softmax denominator of overloaded experts—so penalizing `f_0 * P_0` automatically sends negative gradients to dead experts, pushing their logits back up.
3. **FP32 routing does NOT make Z-Loss redundant:** Even in FP32, unchecked logits saturate softmax (`entropy: 1.49 → 0.88` at `lr=3e-3`) and amplify upstream `bf16` activation noise.
4. **Why fixed `capacity` exists on real hardware:** Stacked 3D batched matmuls `(E, capacity, D)` and multi-GPU Expert Parallelism cannot accept jagged per-expert row lengths without stalling straggler GPUs or triggering OOM.
5. **Why `50%` = 100% of tokens in `top_k = 2` heatmaps:** Each token casts 2 votes to 2 *distinct* experts, so one expert can win at most 1 of every 2 votes (`50%` of total slots = `100%` of tokens).
6. **Why `Mean Load CV` uses `std / mean` over `h[1:]`:** Dividing by `mean` makes load imbalance scale-free across batch sizes (`B = 2` vs `B = 32`), and skipping `step 1` (`h[1:]`) avoids random-init bias before balancing kicks in.

---

## Project Structure & How to Reproduce

```text
mixture_of_experts/
├── moe_lab.py                          # Complete 8-stage MoE lab + unit tests + plotting
├── data/                               # Generated by --stage 0 (train.bin, val.bin, probe.pt)
├── results/                            # JSON logs & 04b_moe8x2_switch.pt checkpoint
├── plots/
│   ├── 01_expert_collapse.png          # Stage 3: Collapse without balancing
│   ├── 02_p17_dense_vs_top1_top2.png   # Stage 4: Switch Aux rescue + Dense vs MoE
│   ├── 03_capacity_drop_vs_loss.png    # Stage 5: Capacity factor & token dropping sweep
│   ├── 04_specialization_heatmap.png   # Stage 6: Domain vs Surface Syntax across L0–L3
│   ├── 05_quality_per_active_flop.png  # Stage 7: DeepSeek-V3 Aux-Free vs Switch vs Dense
│   └── 06_p18_break_gallery.png        # Stage 8: Batch size, Small-data overfit, Seq routing
└── README.md
```

### Run Any Stage Independently
Every stage runs its own mathematical unit assertions first (`test_stage_N()`) and caches completed JSON runs automatically:

```bash
# Install dependencies (use CUDA PyTorch wheel on NVIDIA GPUs!)
pip install torch datasets tiktoken numpy matplotlib

py moe_lab.py --stage 0   # Download & tokenize 50/50 Prose+Code + build probe.pt
py moe_lab.py --stage 1   # 1-batch overfit test + Dense (d_ff=512) baseline
py moe_lab.py --stage 2   # MoELayer unit tests + Iso-Active-FLOP accounting check
py moe_lab.py --stage 3   # Break MoE: Expert Collapse gallery (Plot 1)
py moe_lab.py --stage 4   # Fix MoE: Switch Aux + Router Z-Loss + High-LR stress test (Plot 2)
py moe_lab.py --stage 5   # Capacity Factor & Token Dropping sweep (Plot 3)
py moe_lab.py --stage 6   # Expert Specialization Heatmap on probe.pt (~10s, Plot 4)
py moe_lab.py --stage 7   # DeepSeek-V3: Shared + Fine-Grained + Aux-Loss-Free showdown (Plot 5)
py moe_lab.py --stage 8   # Failure Gallery: Batch Size, Small-Data Overfit, Seq Routing (Plot 6)
```

---

## References
- **Stanford CS336 (Spring 2026):** Lectures 1–4 (*Tokenization, Resource Accounting, Transformer Architectures, Mixture of Experts*)
- **Switch Transformers:** Fedus et al. (2021) — *Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*
- **ST-MoE:** Zoph et al. (2022) — *Designing Stable and Transferable Sparse Expert Models* (Router Z-Loss)
- **Mixtral of Experts:** Jiang et al. (2024) — *Sparse Mixture of Experts & Surface-Syntax Specialization*
- **DeepSeek-V2 / DeepSeek-V3:** DeepSeek-AI (2024) — *Fine-Grained Experts, Shared Experts & Auxiliary-Loss-Free Load Balancing*
