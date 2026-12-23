In 2,000-step runs on a mixed English prose and Python code corpus (`16.38M` training tokens processed), a fine-grained sparse model with 32 routed experts (top-3 selected per token) plus 1 always-on shared expert reached `2.0860` validation loss (`8.05` perplexity), compared to `2.2237` (`9.24` perplexity) for the dense baseline—a **12.9% perplexity reduction** at **+0.21% estimated active FLOPs/step**, paid for with **+73.8% more total parameters** (`26.94M` vs. `15.50M`). The main limitations are that all runs use a single random seed (`seed=42`) at small scale (83.1% of active parameters sit in tied token embeddings), the dense baseline log was collected on CPU (FP32) while the MoE runs used CUDA (`bfloat16`), and the FLOP proxy omits attention, non-matmul operations, and unbatched MoE dispatch overhead, so sparse models did not train faster in wall-clock time.

---

## Headline Results (2,000 Steps, Comparable Active FLOPs)

All runs below use `d_ff_active = 512`, `B = 32`, `T = 256` (`8,192` tokens/step; `16.38M` tokens total), cosine LR schedule (`1e-3` to `1e-4`), and `seed = 42`. Metrics are verified directly from `results/*.json`.

| Model | Notation ($E, k, S$) | Total Params | Active Params | Est. Training FLOPs/Step | Val Loss | Perplexity | Final `aux_loss` | Final `CV` | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Dense (`d_ff=512`) | — | 15.50M | 15.50M | 761.93 G | 2.2237 | 9.24 | 0.0000 | — | Baseline (`01_dense_512.json`; CPU/FP32) |
| MoE `8×2` (Forced E0) | $E=8, k=2, S=0$ | 20.23M | 15.51M | 762.34 G | 2.2710 | 9.69 | 0.0000 | 2.828 | All slots forced to Expert 0 (`03c`) |
| MoE `8×2` (No Balance) | $E=8, k=2, S=0$ | 20.23M | 15.51M | 762.34 G | 2.2241 | 9.25 | 0.0000 | 1.006 | Severe imbalance, no gain over Dense (`03a`) |
| MoE `2×1` (Switch Aux)\* | $E=2, k=1, S=0$ | 17.08M | 15.50M | 762.03 G | 2.2616 | 9.60 | 0.0400 | 0.037 | Pre-fix `top_k=1` normalization bug (`04a`) |
| MoE `8×2` (Switch Aux + Z) | $E=8, k=2, S=0$ | 20.23M | 15.51M | 762.34 G | 2.2040 | 9.06 | 0.0402 | 0.098 | Balanced routed MoE (`04b`) |
| MoE `16+1` (Aux-Free + Z) | $E=16, k=3, S=1$ | 20.63M | 15.52M | 762.74 G | 2.1407 | 8.51 | 0.0000 | 0.075 | Fine-grained + shared + bias balance (`07a`) |
| MoE `32+1` (Aux-Free + Z) | $E=32, k=3, S=1$ | 26.94M | 15.53M | 763.54 G | 2.0860 | 8.05 | 0.0000 | 0.170 | Lowest val loss (`07b`); +73.8% total params |

\*`04a_moe2x1_switch.json` was run before the `top_k=1` weight-normalization fix (see Failure Analysis below) and was not rerun after the patch. Two additional 2,000-step imbalance runs (`03b_moe8x2_rigged_nobalance` at `2.2019` and `04c_moe8x2_rigged_recovered` at `2.1950`) are reported in the failure analysis section.

### Notation and FLOP Accounting

- **$E$ (`num_routed`)**: number of routed experts available per layer.
- **$k$ (`top_k`)**: number of routed experts selected per token.
- **$S$ (`num_shared`)**: number of always-on shared experts per layer.
- **Model labels**: $E \times k$ (e.g., `8×2`) denotes $E$ routed experts available, $k$ selected per token, and $S = 0$. $E + S$ (e.g., `16+1`, `32+1`) denotes $E$ routed experts available with $k = 3$ selected per token plus $S = 1$ always-on shared expert.
- **Perplexity**: $\text{PPL} = e^{\text{val\_loss}}$. Using rounded endpoints (`8.05` vs. `9.24`), `32+1` is `12.88%` lower (`12.86%` unrounded) than Dense at `0.21%` higher estimated FLOPs/step (`763.54` vs. `761.93` GFLOPs).
- **Load imbalance `CV`**: coefficient of variation of routed slot counts (`std / mean`), averaged across the 4 transformer layers.

Estimated training FLOPs per step are computed in `account_model()` (`moe_lab.py`) as:

$$\text{FLOPs/step} = 6 \cdot P_{\text{active}} \cdot B \cdot T, \qquad P_{\text{active}} = P_{\text{total}} - L \cdot (E - k) \cdot (3 \, d_{\text{model}} \, d_{\text{ff,expert}})$$

where $2 \cdot P_{\text{active}}$ approximates forward matmuls and $4 \cdot P_{\text{active}}$ approximates backward matmuls per token. **This proxy omits:**

1. Attention score and value matmuls ($Q K^\top$ and $A V$, scaling with $B T^2 d_{\text{model}}$).
2. Non-matmul operations: RMSNorm, RoPE, softmax, SwiGLU elementwise ops, router losses, and bias updates.
3. MoE systems overhead: Python-loop dispatch over $E$ experts, `torch.where` / `index_add_` gather-scatter, and memory footprint/bandwidth for all $P_{\text{total}}$ weights and AdamW states.
4. Embedding accounting nuance: `wte` and `lm_head` are weight-tied (`50,304 × 256 = 12.88M`, or 83.1% of Dense active parameters), so `wte` is counted once in $P_{\text{active}}$ as a proxy for the `lm_head` matmul rather than the embedding lookup.

Consequently, comparable estimated FLOPs/step does **not** imply faster training, equal wall-clock time, equal VRAM usage, or equal parameter counts.

---

## Experimental Setup

- **Hardware & precision:** Reported as a single 6 GB NVIDIA RTX 4050 Laptop GPU (CUDA 12.8) using `torch.amp.autocast("cuda", dtype=torch.bfloat16)` with the router forced to FP32 (`autocast(enabled=False)`). **Caveat from logs:** `01_dense_512.json` logged `1,203 tok/s` mean throughput, reflecting that I initially ran Stage 1 on a CPU-only PyTorch install (FP32) before switching to the CUDA wheel for Stages 3–8 (`13.7k–23.9k tok/s`). Hardware metadata is not recorded inside the JSON logs.
- **Backbone (`MiniLM`):** 4 Pre-RMSNorm blocks, `d_model = 256`, `n_head = 4` (`head_dim = 64`), `block_size = 256`, half-split RoPE ($\theta = 10{,}000$), causal SDPA, bias-free SwiGLU FFN (`d_ff_active = 512`), tied `wte`/`lm_head`, and residual projection initialization $\sigma = 0.02 / \sqrt{2 \cdot n_{\text{layer}}}$.
- **Dataset & tokenizer:** I mixed two domains at a 50/50 target token ratio (`5M` target tokens each) so routing could be probed across both domain and syntax: English prose (`roneneldan/TinyStories`, `text`) and Python code (`Nan-Do/code-search-net-python`, `code`). Text was tokenized with `tiktoken` GPT-2 BPE plus `<|endoftext|>` (`50256`), with `vocab_size` padded to `50,304`. Documents were shuffled with `random.Random(42)` and split **95% train / 5% validation at document boundaries**.
- **Corpus size vs. training tokens processed:**
  - *Corpus size (reported in prior README; binaries not committed):* `9,480,242` train tokens (`data/train.bin`), `521,517` validation tokens (`data/val.bin`), and `50,799` labeled probe tokens (`data/probe.pt`).
  - *Tokens processed during training (verified from `moe_lab.py` and logs):* `2,000` steps × `B=32` × `T=256` = **`16,384,000` tokens** (`~1.73` epochs over the reported train split) for headline runs; `8,192,000` tokens for 1,000-step runs (Stages 5, 8b, 8c); `4,096,000` tokens for 500-step Z-loss runs (Stage 4d/4e); and `204.8K–3.28M` tokens for 400-step batch-size runs (Stage 8a).
- **Optimization:** AdamW (`lr = 1e-3`, $\beta = (0.9, 0.95)$, weight decay `0.1` on tensors with `dim >= 2`, `0.0` otherwise), linear warmup (`min(100, steps // 10)`) + cosine decay to `0.1 * lr`, gradient clipping `1.0`, `seed = 42`. Validation loss is averaged over 20 random validation batches every 100 steps.

### What Changed Across Variants

- **Dense (`d_ff=512`) $\to$ `8×2` Switch (`d_ff_expert=256`, `top_k=2`):** Replaced the single dense FFN with 8 routed experts (+30.5% total parameters), Switch auxiliary load-balancing loss ($\alpha = 0.01$), and router Z-loss ($\alpha_z = 10^{-3}$).
- **`8×2` Switch $\to$ `16+1` and `32+1` DeepSeek-style (`d_ff_expert=128`, `top_k=3`, `num_shared=1`):** I changed **three mechanisms together**—(1) finer-grained experts, (2) one always-on shared expert, and (3) auxiliary-loss-free bias balancing ($\alpha = 0$, $\gamma = 10^{-3}$, retaining $\alpha_z = 10^{-3}$). Because these were not ablated individually, the `0.0633`-nat improvement from `8×2` (`2.2040`) to `16+1` (`2.1407`) at nearly matched total parameters (`20.23M` vs. `20.63M`) cannot be attributed to any single one of those three changes alone.

![Stage 7: Validation loss vs. cumulative active FLOPs, load imbalance CV, and sparse parameter scaling](plots/05_quality_per_active_flop.png)
*Figure 1 (Stage 7): Left — validation loss vs. estimated cumulative active FLOPs. Center — load imbalance CV over training; aux-loss-free bias updates reduce CV below 0.20 without an auxiliary loss term. Right — final validation loss vs. total parameters at ~15.5M active parameters.*

---

## Failure Analysis and Debugging

### 1. The `top_k = 1` Weight-Normalization Bug

In Stage 4, `04a_moe2x1_switch` (`E=2, k=1, d_ff_expert=512`) finished at `2.2616` validation loss (`9.60` PPL), worse than Dense (`2.2237`) and nearly as poor as `03c_moe8x2_forced_e0` (`2.2710`).

The cause was unconditional Top-K renormalization in my initial `MoELayer.forward`:

```python
# Initial buggy version (used during Stage 4, including 04a_moe2x1_switch):
weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)

# Corrected branch currently in moe_lab.py (lines 244-247, applied in Stage 5):
if self.top_k > 1:
    weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)
else:
    weights = topk_vals
```

When `top_k == 1`, `topk_vals` contains a single scalar $p_0$, so $w_0 = p_0 / p_0 = 1$ (up to $\epsilon = 10^{-9}$) and $\frac{\partial w_0}{\partial p_0} = 0$. This cut the **language modeling (cross-entropy) loss gradient** through the scalar gate into `router.weight`:

- **Main LM loss vs. auxiliary losses:** Attention, embeddings, and both experts still received `ce_loss` gradients through the expert outputs and residual stream, so the model trained normally as a whole. However, `router.weight` received gradient **only** from `aux_loss` and `z_loss`, which act directly on pre-TopK `probs` and `logits`.
- **Log confirmation:** `04a_moe2x1_switch.json` ended with near-uniform routing (`last_counts = [3979, 4213]`, `CV = 0.037`, `entropy = 0.6886` vs. maximum $\ln 2 = 0.6931$, `z_loss = 0.000061`). Each expert effectively saw a near-random half of the tokens without LM-guided specialization.
- **Scope of impact:** Only `04a_moe2x1_switch.json` uses `top_k = 1` and predates the fix. All other runs use `top_k >= 2` and were unaffected. **I did not rerun `2×1` after applying the fix**, so no post-fix `2×1` result exists in `results/`.

### 2. Expert Imbalance and Load-Balancing Rescue

Untrained routing on random inputs looks deceptively balanced (reported `CV = 0.164`, `entropy = 1.954` vs. $\ln 8 = 2.079$). Once trained without load balancing (`aux_alpha = 0`), routing became heavily skewed:

- **`03a_moe8x2_nobalance` (`val = 2.2241`, `CV = 1.006`):** Last-layer slot counts (out of `16,384`; uniform = `2,048`) were `[16, 299, 6759, 2969, 511, 521, 3854, 1455]`. Despite +30.5% total parameters, validation loss matched Dense (`2.2237`).
- **`03b_moe8x2_rigged_nobalance` (`init_b[0] = +2.0`, `val = 2.2019`, `CV = 1.296`):** Last-layer counts were `[8178, 186, 5816, 1, 1, 1, 0, 2201]`. Expert 0 took `8,178 / 8,192` tokens (`99.8%`, the theoretical ceiling of `50%` of `top_k=2` slots), leaving 4 experts effectively dead. Notably, on this single seed its validation loss (`2.2019`) was still slightly lower than both `03a` (`2.2241`) and Dense (`2.2237`)—possibly because Expert 0 acted like a de facto shared expert alongside Experts 2 and 7, or simply due to single-seed variance (untested).
- **`03c_moe8x2_forced_e0` (`val = 2.2710`, `CV = 2.828`):** Forcing both `top_k=2` slots to Expert 0 collapses effective FFN width to `d_ff = 256` and degrades validation loss by `+0.0473` nats relative to Dense.
- **Rescue with Switch Aux + Z-Loss (`04b`, `04c`):** Adding Switch auxiliary loss ($\alpha = 0.01$) and Z-loss ($\alpha_z = 10^{-3}$) kept `04b` balanced (`CV = 0.098`, `val = 2.2040`) and rescued the rigged initialization in `04c` from `CV = 1.271` at step 1 to `0.205` at step 200 and `0.095` at step 2,000 (`val = 2.1950`, last-layer counts `[2234, 2114, 2045, 1709, 2246, 1690, 2084, 2262]`).

![Stage 3: Expert load distribution for untrained, unbalanced, and rigged-init 8x2 MoE](plots/01_expert_collapse.png)
*Figure 2 (Stage 3): Last-layer routed token share (%) across 8 experts. Untrained routing appears balanced, whereas training without load balancing starves multiple experts.*

![Stage 4: Validation loss, router entropy, and load imbalance CV for Dense and MoE variants](plots/02_p17_dense_vs_top1_top2.png)
*Figure 3 (Stage 4): Switch aux loss + Z-loss stabilizes `8×2` routing and recovers the rigged Expert 0 initialization. `MoE 2×1` (green) underperforms Dense due to the pre-fix `top_k=1` normalization bug.*

### 3. Stress Tests: Batch Size, Small-Data Overfitting, and Sequence Routing

In Stage 8, I tested three failure regimes on the same codebase:

![Stage 8: Batch-size throughput/CV sweep, 5% small-data overfitting, and token vs. sequence routing](plots/06_p18_break_gallery.png)
*Figure 4 (Stage 8): Left — throughput and mean load CV across batch sizes (`B = 2..32`, 400 steps). Center — train/val curves on 5% of training data (1,000 steps). Right — token-level vs. sequence-level routing (1,000 steps).*

- **Batch-size throughput and load noise (`08a_batch_B*.json`, 400 steps, `8×2` Switch):**
  - *Observed:* Across `B = 2, 4, 16, 32` (`512` to `8,192` tokens/step), mean load CV over logged steps `h[1:]` fell monotonically from `0.596` $\to$ `0.469` $\to$ `0.259` $\to$ `0.189` (`3.15×` reduction). Mean throughput rose from `7,804` (`B=2`) $\to$ `12,965` (`B=4`) $\to$ `26,225 tok/s` (`B=16`), then dropped to `10,350 tok/s` at `B=32`.
  - *Hypothesis:* Smaller batches produce noisier per-step expert load counts due to finite-sample variance. The sharp throughput drop at `B=32` is likely caused by 6 GB VRAM pressure (e.g., `(8192, 50304)` FP32 cross-entropy logits spilling into Windows shared system RAM) or laptop thermal throttling; VRAM was not directly logged in the JSON outputs.
- **Small-data overfitting (`08b_smalldata_*.json`, `data_frac = 0.05`, 1,000 steps / `8.19M` tokens, ~17 epochs over the reported `~474K`-token slice):**
  - *Observed:* Both Dense (`15.50M` params) and `32+1` MoE (`26.94M` params) reached their lowest validation loss at step 400 (`3.1421` Dense vs. `3.0753` MoE) and then overfit sharply through step 1,000. At step 1,000, `32+1` MoE had lower training loss (`0.8803` vs. `1.2830`) and a slightly larger train–val gap (`+2.7416` vs. `+2.6701`), yet ended with lower absolute validation loss (`3.6219` vs. `3.9531`). On the same GPU, `32+1` MoE also ran slower than Dense (`6,380` vs. `9,693 tok/s`).
  - *Hypothesis:* Each routed expert in `32+1` receives gradient updates on only `3/32 ≈ 9.4%` of tokens per step on average, which may act as implicit structured regularization on repeated data relative to updating 100% of dense FFN weights every step—this remains a hypothesis and was not isolated experimentally.
- **Token-level vs. sequence-level routing (`05_moe8x2_cf_none.json` vs. `08c_moe8x2_seq_routing.json`, 1,000 steps):**
  - *Observed:* Averaging hidden states across each sequence (`x.mean(dim=1)`) so all 256 tokens share one expert pair degraded validation loss from `2.4179` to `2.5556` (`+0.1377` nats) and increased mean load CV `4.2×` (`0.147` $\to$ `0.617`).

---

## Additional Experiments and Derivations

<details>
<summary><strong>Stage 4d/4e: High-LR Router Z-Loss A/B Test (FP32 Router, lr = 3e-3, 500 steps)</strong></summary>

To test whether Router Z-Loss ($\alpha_z = 10^{-3}$) still matters when the router already runs in FP32, I ran two 500-step `8×2` Switch models at `lr = 3e-3` (`04d_highlr_noz.json` vs. `04e_highlr_zloss.json`):

| Step | `z_alpha = 0` Val Loss / Entropy | `z_alpha = 1e-3` Val Loss / Entropy | Val Diff (`z - noz`) |
| :---: | :---: | :---: | :---: |
| 100 | 4.2717 / 1.490 | 4.2006 / 1.755 | -0.0711 |
| 200 | 3.6330 / 1.098 | 3.6014 / 1.556 | -0.0316 |
| 300 | 3.2948 / 0.932 | 3.2702 / 1.510 | -0.0246 |
| 400 | 3.0933 / 0.915 | 3.0712 / 1.484 | -0.0221 |
| 500 | 2.9753 / 0.878 | 2.9531 / 1.494 | -0.0222 |

*Observation:* Even with an FP32 router, omitting Z-loss allowed router entropy to drop to `0.878` by step 500, while `z_alpha = 1e-3` maintained entropy at `1.494` and yielded lower validation loss at all five checkpoints. Note that `max_logit` was not saved in the JSON history entries.

</details>

<details>
<summary><strong>Stage 5: Expert Capacity Factor and Token Dropping Sweep (1,000 steps)</strong></summary>

Each expert was capped at $\text{capacity} = \max\left(1, \left\lceil \text{CF} \cdot \frac{N_{\text{tok}} \cdot k}{E} \right\rceil\right)$, slicing overflow tokens in batch order (`tok_idx[:capacity]`) so dropped slots contribute zero to the residual stream (`05_moe8x2_cf_*.json`):

| Capacity Factor (`CF`) | Final Drop Rate | Final Val Loss (1k steps) | Delta vs. Dropless |
| :---: | :---: | :---: | :---: |
| 0.50 | 50.0% | 2.6438 | +0.2259 |
| 0.75 | 25.1% | 2.5800 | +0.1621 |
| 1.00 | 3.0% | 2.4670 | +0.0491 |
| 1.25 | 0.0% | 2.4155 | -0.0024 |
| None (Dropless) | 0.0% | 2.4179 | 0.0000 |

![Stage 5: Token drop rate vs. final validation loss across capacity factors](plots/03_capacity_drop_vs_loss.png)
*Figure 5 (Stage 5): Dropping even 3.0% of slots at `CF = 1.0` adds `+0.049` nats; `CF = 1.25` eliminates dropping (`0.0%`) and matches dropless training.*

</details>

<details>
<summary><strong>Stage 6: Expert Specialization Probe on 04b_moe8x2_switch (Reported Console Metrics + Saved Heatmap)</strong></summary>

Running `04b_moe8x2_switch.pt` on `data/probe.pt` (`50,688` tokens = `198 × 256` sequences) produces the layer-by-layer routing distribution below. Every row sums to `100%` (uniform = `12.5%`; theoretical single-cell max for `top_k = 2` is `50%`, corresponding to 100% of tokens in that category selecting that expert as one of their two choices).

![Stage 6: Domain and surface-syntax routing percentages across Layers 0-3](plots/04_specialization_heatmap.png)
*Figure 6 (Stage 6): Routing share (%) by macro domain (Prose vs. Code) and surface syntax category across Layers 0–3.*

The following per-layer MAD (`mean(|share - 12.5%|)`) values are **reported results** from the prior README (no Stage 6 JSON log or checkpoint is committed to the repository, though the heatmap above matches the underlying percentages):

| Layer | Macro Domain (`Prose / Code`) MAD (reported) | Surface Syntax MAD (reported) | Observed Pattern in Heatmap |
| :---: | :---: | :---: | :--- |
| Layer 0 | 3.54% | 10.58% | Mostly syntax-driven (`Space` 86% in E2/E5; `Punct` 75% in E1/E6) |
| Layer 1 | 3.76% | 9.52% | Still syntax-dominated (`Digit` 50% in E0) |
| Layer 2 | 5.47% | 8.63% | Domain separation emerging |
| Layer 3 | 8.32% | 9.18% | Prose concentrated in E0/E1/E6 (69% of Prose, 8% of Code); Code in E3/E4/E5/E7 (83% of Code, 17% of Prose) |

</details>

<details>
<summary><strong>Routing Loss and Bias-Update Equations Implemented in moe_lab.py</strong></summary>

- **Switch auxiliary loss & Router Z-loss (Stage 4):**
  $$\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^{E} f_i P_i, \qquad \mathcal{L}_{z} = \alpha_z \cdot \frac{1}{N_{\text{tok}}} \sum_{t=1}^{N_{\text{tok}}} \left(\log \sum_{i=1}^{E} e^{z_{t,i}}\right)^2$$
  where $f_i = \text{counts}_i / (N_{\text{tok}} \cdot k)$ is the non-differentiable discrete load fraction and $P_i = \frac{1}{N_{\text{tok}}} \sum_t p_{t,i}$ is the mean **pre-TopK** softmax probability (keeping dead experts in the softmax denominator so their logits receive negative gradients when other experts are overloaded).
- **Auxiliary-loss-free bias balancing (Stage 7, DeepSeek-V3 style):**
  Top-K indices are selected from `probs + expert_bias` (with `expert_bias` non-differentiable), gating weights are gathered from unbiased `probs`, and after each training step:
  $$b_i \leftarrow b_i + \gamma \cdot \text{sign}\!\left(\frac{N_{\text{tok}} \cdot k}{E} - \text{counts}_i\right), \qquad \gamma = 10^{-3}$$

</details>

---

## Limitations and Future Work

### Limitations
1. **Single random seed:** Every run used `seed = 42` with no multi-seed error bars. Run-to-run variance is non-trivial relative to smaller gaps (e.g., `04c_moe8x2_rigged_recovered` finished at `2.1950` vs. `2.2040` for clean `04b_moe8x2_switch`, and unbalanced rigged `03b` finished at `2.2019` vs. `2.2241` for `03a`).
2. **Hardware/precision confound on the dense baseline:** `01_dense_512.json` ran on CPU in FP32 (`1,203 tok/s`), whereas Stages 3–8 ran on CUDA with `bfloat16` autocast (`13.7k–23.9k tok/s`).
3. **FLOP proxy vs. wall-clock cost:** `6 * P_active * B * T` ignores attention matmuls, memory traffic, and MoE dispatch. Because `MoELayer` loops over experts in Python, sparse models had lower GPU throughput than Dense (in Stage 8b on the same GPU, `32+1` MoE ran at `6,380 tok/s` vs. `9,693 tok/s` for Dense) and required more VRAM for total parameters and optimizer states.
4. **Confounded Stage 7 improvements:** Fine-grained experts, the shared expert, and aux-loss-free bias balancing were enabled together without single-factor ablations.
5. **Scale and missing rerun:** Models are small (`15.5M–26.9M` total parameters, `83.1%` in tied embeddings) trained for `16.38M` tokens, and `2×1` (`top_k=1`) was not rerun after fixing the normalization bug.

### Future Work
A direct follow-up experiment would compare Dense (`d_ff=512`), `8×2` Switch, and `16+1` / `32+1` DeepSeek-style MoE at **equal elapsed wall-clock training time** on the same GPU and precision (`bfloat16`) across **3–5 random seeds**, logging mean ± std validation loss, peak VRAM, and tokens/sec—and ideally replacing the Python expert loop with batched/grouped matmuls and ablating the shared expert, fine-grained split, and aux-loss-free balancing separately.

---

## Reproducibility

### Dependencies and Commands

All experiments live in [`moe_lab.py`](moe_lab.py). Each stage runs its unit checks (`test_stage_N`) before training and reuses cached JSON files in `results/` for Stages 5, 7, and 8.

```bash
# Install dependencies (install a CUDA-enabled PyTorch wheel on NVIDIA GPUs)
pip install torch datasets tiktoken numpy matplotlib

# Run stages sequentially from mixture_of_experts/
python moe_lab.py --stage 0   # Stream datasets, tokenize, build data/{train.bin,val.bin,probe.pt}
python moe_lab.py --stage 1   # 1-batch overfit check + Dense (d_ff=512) baseline
python moe_lab.py --stage 2   # MoELayer unit tests + active-FLOP accounting check
python moe_lab.py --stage 3   # Unbalanced / rigged / forced-E0 runs (plots/01_expert_collapse.png)
python moe_lab.py --stage 4   # Switch Aux + Z-loss + high-LR Z-loss A/B (plots/02_p17_dense_vs_top1_top2.png)
python moe_lab.py --stage 5   # Capacity factor sweep (plots/03_capacity_drop_vs_loss.png)
python moe_lab.py --stage 6   # Specialization probe (plots/04_specialization_heatmap.png)
python moe_lab.py --stage 7   # 16+1 and 32+1 DeepSeek-style runs (plots/05_quality_per_active_flop.png)
python moe_lab.py --stage 8   # Batch size, 5% small-data, and sequence-routing suite (plots/06_p18_break_gallery.png)
```

*(Note: invoke individual stages `0`–`8` rather than `--stage all`, as the CLI dispatcher in `moe_lab.py` uses `elif` branches.)*

### Missing Artifacts Not Committed to the Repository
- **`data/train.bin`, `data/val.bin`, `data/probe.pt`:** Not committed (only 500-document raw text samples `data/tinystories_samples.txt` and `data/python_sample.txt` are tracked). Regenerate them with `python moe_lab.py --stage 0` (requires network access to HuggingFace datasets `roneneldan/TinyStories` and `Nan-Do/code-search-net-python`).
- **`results/04b_moe8x2_switch.pt`:** Required by `--stage 6`; not committed to git. Regenerate by running `--stage 4` (which saves the checkpoint when `save_ckpt=True`).
- **Stage 6 console log & hardware telemetry:** The Stage 6 MAD table and top-8 tokens per expert are not saved to a JSON file, and GPU model / VRAM usage are not logged in `results/*.json`.

---

## Sources and Attribution

This lab draws on:
- **Stanford CS336 (Spring 2026):** Lectures 1–4 (*Tokenization, Resource Accounting, Transformer Architectures, Mixture of Experts*)
- **Ahmad Osman's LLM Engineering Projects:** Projects P17 & P18 (MoE implementation and failure-mode suite)
- **Switch Transformers:** Fedus et al. (2021) — *Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*
- **ST-MoE:** Zoph et al. (2022) — *Designing Stable and Transferable Sparse Expert Models* (Router Z-Loss)
- **Mixtral of Experts:** Jiang et al. (2024) — *Sparse Mixture of Experts*
- **DeepSeek-V2 / DeepSeek-V3:** DeepSeek-AI (2024) — *Fine-Grained Experts, Shared Experts, and Auxiliary-Loss-Free Load Balancing*
