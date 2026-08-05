# Proposal: Single-Softmax Multi-Token Prediction

**Status:** Variants A and B implemented and CPU-tested (see "How to run" at the bottom)
**Goal:** faster inference — predict 2 tokens per forward pass — while keeping model capability
**Target:** `scripts/base_train.py` / `nanochat/gpt.py`
**Cost:** zero new parameters, ~10 lines of loss code, negligible runtime overhead

The decision metric is: `val/mtp_pair_acc` (greedy speculative acceptance rate; expected
decode speedup ≈ 1 + pair_acc) at ~zero regression in `val/bpb` and CORE vs. baseline.

## TL;DR

Train the existing next-token softmax to encode the next *K* tokens at once, using a
weighted sum of cross-entropies toward the next K ground-truth tokens with strictly
decreasing weights. At predictable positions the model converges to a distribution
whose top-1 is token t+1 and top-2 is token t+2, so an ordered pair can be read off a
single distribution by sorting probabilities. Wrapped in speculative verification,
this yields a draft mechanism for 2-tokens-per-forward decoding with **zero extra
parameters** — no extra heads, no extra modules, no memory cost.

This is a deliberately minimal alternative to head-based MTP (Meta's parallel heads,
DeepSeek-V3's sequential MTP module). Those add parameters to gain a *separate*
distribution per future position. We instead ask: how much multi-token signal can the
*existing* distribution carry, and at what cost to calibration? Both answers are
measurable cheaply, and the experiment is nearly free to run.

## Background

Multi-token prediction (MTP) trains a language model to predict several future tokens
per position instead of only the next one. Two motivations from the literature:

1. **Densified training signal / better representations** — Gloeckle et al. 2024
   ("Better & Faster LLMs via Multi-token Prediction") report quality gains,
   primarily on code and at ≥3B params.
2. **Self-speculative decoding** — DeepSeek-V3 keeps one extra MTP module at
   inference to draft token t+2, verified by the main model, for ~1.5–1.8× decode
   speedup with zero quality loss (verification makes wrong drafts harmless).

Standard MTP buys these with extra parameters: a full extra transformer block plus
(shared) unembedding per offset. At nanochat scale that is real machinery: optimizer
group surgery, checkpoint compatibility, FLOPs accounting, logits-memory management.
This proposal explores the opposite corner of the design space first.

## The idea

At each position t the model already produces one distribution p over the vocabulary.
Instead of training p only toward the next token y₁ = x_{t+1}, train it toward the
next K tokens with strictly decreasing weights (K=2 case shown):

```
L(t) = -w₁ · log p(y₁) - w₂ · log p(y₂),      w₁ > w₂ > 0
```

where y₂ = x_{t+2}. Decode rule at predictable positions: **highest-probability token
→ t+1, second-highest → t+2.**

Intuition by example: for the pair ("new", "york"), the trained model should output
something like p = [0.5 new, 0.4 york, 0.1 rest]; for ("york", "new") it should
output [0.5 york, 0.4 new, 0.1 rest]. Order is carried by magnitude.

### Property 1: the loss prefers the correct order

Swapping the probability masses a > b assigned to y₁ and y₂ changes the loss by

```
ΔL = (w₁ - w₂) · log(a/b)  >  0
```

so pairing the larger mass with the earlier token is *always* strictly preferred, for
any decreasing weights (rearrangement inequality). Concretely, for target pair
("new", "york") with w₁=0.6, w₂=0.3:

| candidate p over [new, york, rest] | loss |
|---|---|
| [0.5, 0.4, 0.1] (correct order) | **0.691** |
| [0.4, 0.5, 0.1] (swapped)       | 0.758 |

Generalizes to K > 2 with w₁ > w₂ > … > w_K: any transposition away from the true
order raises the loss.

### Property 2: known fixed point ("template")

Cross-entropy's minimizer is the expected target. At a *deterministic* context
(continuation fully predictable), the optimal output is exactly

```
p*(y₁) = w₁/(w₁+w₂),   p*(y₂) = w₂/(w₁+w₂),   0 elsewhere.
```

So the trained model's output at pair-predictable positions converges to a known
signature, which gives us a cheap confidence test at decode time: propose two tokens
only when the observed top-2 masses approximately match the template; otherwise fall
back to ordinary one-token decoding.

### Property 3: separable knobs

- **w₂** controls how much probability mass is diverted from calibrated next-token
  prediction → controls bpb/CORE damage.
- **w₁ − w₂** controls the strength of the order-discrimination margin.

These are independent, so we can run w₁ = 1.0, w₂ ∈ {0.05, 0.1, 0.2}: strong ordering
signal, small calibration tax. The (0.5, 0.4)-style corner maximizes pair signal but
sits at the edge of failure mode 2 below — we approach it only if the small-w₂ runs
look clean.

## Known limitations (stated up front)

All of the following compress to one sentence: **the output layer assigns exactly
one number to each vocabulary token**, so "york is my guess for t+1" and "york is my
guess for t+2" must share the same number p(york), and the trunk's knowledge of
*which* position a token belongs to is destroyed at this interface. Note this is an
output-interface bottleneck, not a knowledge bottleneck — input-side positional
encoding (RoPE) does not address it, since it improves what h_t knows, not how many
numbers per token the readout can express. See Variant B below for the fix this
observation suggests.

The general object we would *like* to learn — the joint distribution
P(x_{t+1}, x_{t+2} | ctx) — has V²−1 degrees of freedom and cannot fit in a single
V-dim softmax (V−1 DOF). What the loss provably converges to is the weighted mixture
of marginals:

```
p*(v) = w̄₁·P(x_{t+1}=v | ctx) + w̄₂·P(x_{t+2}=v | ctx)     (w̄ = normalized weights)
```

This is exact and has three structured consequences at **ambiguous** positions:

**1. Branch mixing.** Context with 50/50 continuation "new york" vs "san francisco",
w=(0.5, 0.4): the optimum is p = [0.25 new, 0.25 san, 0.20 york, 0.20 francisco].
Top-2 decode yields "new san" — a pair from neither branch. Not a training failure;
this *is* the loss's optimum there.

**2. Skip-ahead argmax corruption.** Ambiguous t+1 plus certain t+2 can put the t+2
token on top. Context "…, ⟨he|she⟩ said" with w=(0.5, 0.4):
p = [0.25 he, 0.25 she, 0.40 said] → greedy decoding emits "said", skipping the
pronoun. Constraint: **w₂ < w₁ · (typical top-1 confidence)** to protect ordinary
greedy decoding. This is the hard reason to keep w₂ small.

**3. Confounding.** A deterministic pair (p = [0.5 york, 0.4 new]) and a plain
55/45-ambiguous next token produce nearly identical outputs. The template test
filters most of this but has irreducible false positives.

**Mitigation for all three: speculative verification.** Use the top-2 pair only as a
*draft*; verify with the model's own next forward pass (standard speculative
decoding). Wrong pairs are rejected — zero correctness cost, only lost speedup. The
scheme's value then reduces to two empirical numbers: acceptance rate and calibration
tax.

Expected additional casualty: **val bpb rises mechanically** (true next token gets at
most ~w₁/(w₁+w₂) of the mass at predictable positions), and **CORE** may dip since it
is likelihood-based. At small w₂ the auxiliary term is structured label smoothing
(mass toward the actual future instead of uniform), which is plausibly bpb-neutral or
mildly positive — that would be the headline finding if it occurs.

Edge cases: y₁ == y₂ (repeated tokens) needs no special loss handling — the token
receives both weights; the pair is simply not order-decodable there. The final
position of each row has no y₂ → mask with the existing `ignore_index=-1`. Packed
rows mean y₂ can cross a document boundary, but the baseline y₁ loss already crosses
boundaries identically, so behavior is consistent.

## Variant B: RoPE-style offset rotations — K distributions, still zero parameters

RoPE disambiguates "same token, different position" in attention by rotating vectors
by a position-dependent angle before a shared dot product. The same trick applies at
the readout:

```
logits_k = lm_head( R_k · h ),      k = 1..K,   R_1 = I
```

with R_k a **fixed** block-diagonal 2D rotation (RoPE-style frequencies, angle ∝ k).
Zero learnable parameters; the model learns to arrange h so that the identity frame
reads out t+1 and the rotated frame reads out t+2. One hidden vector, K reading
frames, K genuinely separate distributions. Losses: plain CE per frame,
`L = CE(logits_1, y₁) + λ·CE(logits_2, y₂)`.

Effect on the limitations above:

- **Calibration tax: eliminated.** Frame 1 is the untouched next-token distribution
  trained with plain CE — no mass diverted, no w₂ constraint, bpb/CORE near-baseline
  by construction.
- **Skip-ahead corruption (2): impossible** — frames don't compete for mass.
- **Confounding (3) / template test: unnecessary** — decode is argmax per frame;
  y₁==y₂ collisions stop being a special case.
- **Branch mixing (1): remains in reduced form.** Frame 2 learns the marginal
  P(x_{t+2}|ctx), so its argmax can be inconsistent with frame 1's choice at
  ambiguous positions — the same limitation as Meta's parallel-head MTP (only
  DeepSeek's sequential conditioning fixes it); speculative verification makes it
  harmless.

Costs: one extra lm_head matmul and one extra (B,T,V) logits tensor per forward
(mitigate with `torch.utils.checkpoint` around the frame-2 readout+CE, or sequential
loss computation), and the shared unembedding now serves two reading frames (standard
in the MTP literature, but a real capacity question at small d). Rotations are
preferred over arbitrary fixed maps because they preserve norms (composing cleanly
with the final `norm(x)`) and extend to K>2 via angle ∝ k.

This gives a three-rung ladder of increasing cost:
**(A)** single-softmax weighted CE — 0 params, subject to the ceiling above; retains
independent interest as structured label smoothing.
**(B)** offset rotations — 0 params, K real distributions, ~1 extra lm_head matmul;
likely dominates A for the speculative-decoding goal.
**(C)** learned per-offset maps `logits_k = lm_head(W_k·h)` — ~1.6M params at d20,
strictly more expressive than B (B is C with W_k frozen to a rotation).

## Experimental plan

All ablations at d12 (the reference depth where nanochat hyperparameters are tuned),
identical token horizon, then one d20 confirmation run if results warrant.

**Phase 0 — measure the ceiling (no training).** On a baseline checkpoint, measure
what fraction of FineWeb positions are "pair-predictable" (model's top-1 correct at
t+1 AND the t+2 token confidently identifiable). This bounds achievable speculative
acceptance before we spend any training compute.

**Phase 1 — weight sweep.** Runs at w₂ ∈ {0 (baseline), 0.05, 0.1, 0.2} with w₁ = 1.
Track per run:

| metric | side | what it tells us |
|---|---|---|
| val bpb vs baseline | cost | calibration damage |
| CORE vs baseline | cost | downstream likelihood damage |
| rank-1 accuracy | cost | is the primary task degrading |
| rank-2 hit rate (argsort(z)[1] == y₂) | benefit | raw pair signal |
| template-match rate | benefit | fraction of positions decodable with confidence |
| y₁==y₂ collision rate | context | corpus statistic, measured once |

**Success criteria.**
- *Strong result:* some w₂ where bpb is ~neutral (≤ +0.5% vs baseline) and rank-2 hit
  rate is well above the Phase-0 zero-training baseline → structured label smoothing
  that buys a usable draft signal for free.
- *Useful negative:* rank-2 hit rate plateaus low even at aggressive w₂ → quantifies
  the ambiguity ceiling of single-softmax MTP and motivates the parameter-cheap
  fallback (below).

**Phase 2 (conditional) — speculative decode.** If Phase 1 shows a usable signal,
implement draft-and-verify in `nanochat/engine.py` and measure end-to-end tokens/sec
against `scripts/infer_bench.py` baseline.

**Phase 1b — Variant B arm.** Run the offset-rotation variant at λ ∈ {0.1, 0.3} with
the same metrics (frame-2 top-1 accuracy replaces rank-2 hit rate; template-match
rate is not applicable). Directly comparable to the Variant A sweep since the eval
harness is identical.

**Fallback direction if both zero-parameter rungs disappoint:** Variant C — learned
per-offset maps `logits_k = lm_head(W_k · h)`, ~1.6M params at d20 vs ~42M for a
second full head. This is the bridge to Medusa/DeepSeek-style MTP and inherits this
proposal's evaluation harness unchanged.

## Implementation sketch (nanochat specifics)

Deliberately minimal footprint:

- **Loss** (`nanochat/gpt.py` forward): second `F.cross_entropy` on the *same* logits
  tensor with targets shifted left by one and last column set to −1
  (`ignore_index=-1` already in place). Total loss = w₁·CE₁ + w₂·CE₂. No new
  parameters ⇒ no `setup_optimizer` group changes, no `num_scaling_params` /
  `estimate_flops` changes, no checkpoint format changes.
- **Targets:** derived from the existing y by a shift — **no dataloader changes**
  (`y₂ = cat(y[:,1:], -1)`). All shapes static ⇒ `torch.compile(dynamic=False)` safe.
- **Flags** (`scripts/base_train.py`): `--mtp-w2` (default 0.0 = exactly baseline).
- **Logging:** report `train/loss` as the CE₁ component only, so loss curves remain
  comparable to prior runs; add `train/mtp_loss`, `train/rank2_hit`,
  `train/template_match` wandb series.
- **Eval unchanged:** `evaluate_bpb` and CORE keep calling the standard forward path;
  val bpb stays an apples-to-apples yardstick (and is itself one of the measurements).

## How to run (implemented)

Both variants live behind two flags in `scripts/base_train.py`; the default
(`--mtp-variant none`) is bit-identical to baseline training. No changes to the
dataloader, optimizer groups, or checkpoint format (the rotation is a non-persistent
buffer), so downstream stages (base_eval, chat_sft, engine) are unaffected.

```bash
# baseline (control)
torchrun --nproc_per_node=8 -m scripts.base_train --depth=12 --run=mtp_base

# Variant A: weighted CE on the single softmax
torchrun --nproc_per_node=8 -m scripts.base_train --depth=12 --run=mtp_wce_0.1 \
    --mtp-variant=wce --mtp-weight=0.1

# Variant B: fixed-rotation second readout frame
torchrun --nproc_per_node=8 -m scripts.base_train --depth=12 --run=mtp_rot_0.3 \
    --mtp-variant=rot --mtp-weight=0.3
```

Logged series: `train/loss` is the NTP component only (comparable across all runs,
including baseline); `train/mtp_loss` is the t+2 component; every `--eval-every`
steps, `val/bpb` plus `val/mtp_top1_acc`, `val/mtp_second_acc`, and
`val/mtp_pair_acc` (the greedy acceptance rate). Tests: `tests/test_mtp.py`.

Notes for GPU runs:
- Variant B computes a second (B,T,V) fp32 logits tensor in training; if it OOMs,
  halve `--device-batch-size` (grad accumulation keeps the total batch size).
- The MTP eval path adds one extra torch.compile specialization (one-time cost).

## Risks & expectations

Honest prior: on natural-language FineWeb at nanochat scale, the ambiguity ceiling
(limitations 1–3) likely caps rank-2 hit rate well below what a dedicated head
achieves, and the interesting question is whether small-w₂ runs land in the
"free structured label smoothing + nonzero draft signal" regime. Because the
implementation cost is ~zero and every outcome is quantified by the sweep, the
experiment is worth running regardless: an upside surprise is pure profit and a clean
negative is a publishable-quality data point on the design space.
