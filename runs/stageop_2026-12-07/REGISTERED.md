# STAGE OP — the iterated map itself: does `h_{t+1} = F(h_t)` converge, and when does the answer appear?

Registered 2026-12-07, **before any scorer ran and before anything was
submitted**. Branch `sudoku-dd`. Finding number would be 137.

**NOT APPROVED AND NOT SUBMITTED.** hshunt has not been asked yet; the one-line
question is at the bottom of this file. Nothing in this directory may be run
until it is answered. This file exists because the project's own non-negotiable
is *register the scorer before the first cell lands*, and registration is free.

## Why this stage and not another

The brief is **the smallest or most analytically tractable architecture that
still learns direct deduction**, and hshunt's ranking rule is the iterated map:
*"one operator to analyse rather than sixteen"*. That is what selected
`tied_no_mlp` and made width a separate question from size.

**The operator has never been analysed.** `grep -i` over `FINDINGS.md`,
`LOG.md` and `STATUS.md` returns **zero** occurrences of *spectral*, *Jacobian*,
*fixed point* or *contraction*. Findings 121–136 all score the model's
**output** — `h_rule`, `h_all`, `u`, `s_F` — on rollouts. Not one of them looks
at `F`. The tractability claim is therefore still an argument about the *shape*
of the architecture, not a measurement of the map.

This stage spends no training run and generates no tokens. It is the cheapest
thing on the board that is about the brief rather than about a closed knob.

## The object — the governing cell, all three seeds

`tied_no_mlp L=16 d320`, **613,818 trainable params**, `norm_first=true`,
`nhead=4`, `dim_feedforward=1024` (unused — `no_mlp`), `epochs=50`,
`lr=1e-3` constant, `shuffle_adj=true`, `fall=true`, `d5q4` at `N=48`.
Verified on disk 2026-12-07, 5,087,604 bytes each, mtime 2026-11-11:

| run | seed | checkpoint |
|---|---|---|
| r69 | 0 | `sudoku_n48_tiedwidth_S_2026-11-10/t00_d0320_ff01024_h04_tied_no_mlp_L16_s0/d0320_h04_L16_ff01024_lr1e-03_pre_shuf_fall_noff_tied/model.pt` |
| r70 | 1 | `…/t01_…_s1/d0320_h04_L16_ff01024_lr1e-03_pre_shuf_fall_noff_tied_s01/model.pt` |
| r71 | 2 | `…/t02_…_s2/d0320_h04_L16_ff01024_lr1e-03_pre_shuf_fall_noff_tied_s02/model.pt` |

Run ids are stage POS's, so every number here is comparable to 121–136 without
a remapping. These three are **inside the 79** — no `POS_EXTRA` is involved and
the population is untouched.

## What `F` is, exactly

From `sat_transformer2.py:316–343`, the tied path is

    h_0 = token_embed(x) + pos_embed[:L]
    for t in 0..15:  h_{t+1} = blk(h_t, src_mask=causal, src_key_padding_mask=…)
    z    = readout(encoder.norm(h_16))

with `blk = self.encoder.layers[t % self.n_blocks]` and `n_blocks = 1` for this
checkpoint, so **the same block object is applied sixteen times** and the final
`LayerNorm` is applied once, after the last application only. `loop_scale` is
`None` here (stage LOOP's feedback is off), so there is no extra term inside the
iteration. That is the whole map: one pre-norm attention block, residual, no
MLP.

Because the final norm sits outside the loop, `readout(encoder.norm(h_t))` is
well defined for every `t`, which is what makes M4 below possible at all.

## What is measured — forward passes only, no generation

Teacher-forced forward passes of the reference traces over stage POS's **cached**
instances, `runs/stagepos_2026-11-17/instances` (all 14 `.pkl` present,
verified 2026-12-07; 400 per bin, eval seed start 60,000,000,000). Identical
puzzles to 121–136, so nothing is re-sampled. Capture `h_t` for `t = 0..16` on
valid (non-pad) positions and report, per seed and per density:

- **M1 — step size.** `δ_t = ‖h_{t+1} − h_t‖_F / ‖h_t‖_F`, `t = 0..15`.
- **M2 — direction.** `cos(h_{t+1} − h_t, h_t − h_{t−1})`, `t = 1..15`: whether
  successive updates keep pushing the same way or oscillate.
- **M3 — dimensionality.** Participation ratio of the singular values of the
  centred `h_t` matrix, `(Σσ_i)² / Σσ_i²`, reported as *effective rank* out of
  320.
- **M4 — logit lens.** `z_t = readout(encoder.norm(h_t))`, scored as token
  accuracy **restricted to the forced emissions** that `F_hazard` already
  defines, so the quantity is DD's rule arm read at iteration `t` rather than a
  generic next-token accuracy. Define `t*` = the smallest `t` whose accuracy is
  ≥ 95% of the `t = 16` accuracy.
- **M5 — seeds.** All three scored separately. Nothing is pooled across seeds
  before D5 passes, and `δ_t` is never averaged across densities before M1 is
  reported per density — 126's length-weighting lesson applies to any average
  over positions as well.

## Registered predictions

Each states a bar and the condition under which it MISSES. None of these is
known; 133's lesson is that a `reading()` must be written from the printed
numbers, not before them.

- **S1 — the iteration settles.** `Spearman(δ_t, t) ≤ −0.90` over `t = 1..15`,
  pooled over the 14 densities. **MISS** if `> −0.90`.
- **S2 — but it does not reach a fixed point.** `δ_15 ≥ 0.01`. **MISS** if
  `δ_15 < 0.01`, which would mean the last application changes the state by less
  than a percent and the map has effectively converged before it runs out of
  iterations.
- **S3 — the answer appears early.** `t* ≤ 12` on all three seeds. **MISS** if
  any seed needs `t* > 12`. (Reported per seed either way.)
- **S4 — seeds agree on the map even where they disagree on nothing else.**
  `max_t δ_t^{(i)} / min_t δ_t^{(j)} ≤ 2.0` at every `t` across the three seeds.
  **MISS** if any `t` exceeds 2.0. 133 found these three seeds agree inside
  counting noise on `h_rule`; 134 found a 7.0× spread at `d192`. Whether the
  *trajectory* agrees is a different question from whether the *output* does.
- **S5 — the iteration contracts onto fewer directions.** Effective rank at
  `t = 16` is **below** its value at `t = 1`. **MISS** if it rises.

## Diagnostics — these decide whether any of the above may be quoted

- **D1 — round trip.** The scorer's own loop, re-run from `h_0`, must reproduce
  `model(x)` to `max |Δ| < 1e-5` on every scored batch. A hook that silently
  misses the final `LayerNorm` or re-applies it per iteration would otherwise
  make every `z_t` wrong in the same direction.
- **D2 — it really is one operator.** `n_trainable_params == 613818` and
  `model.n_blocks == 1`, read from the loaded module, not from the path.
- **D3 — tiedness, demonstrated not assumed.** `id(blk)` identical at all 16
  iterations, and `blk.self_attn.in_proj_weight.data_ptr()` identical at all 16.
  127's lesson: a zero or an identity is a bound until the population is counted.
- **D4 — the instances are the published ones.** The 14 `.pkl` md5s must match
  what stage SIB read, and each bin must carry exactly 400 instances.
- **D5 — the three configs differ only in `seed`.** Every other key in
  `config.json` compared pairwise; any other difference stops the stage.
- **D6 — the mask is honoured.** `δ_t` recomputed on a batch re-ordered and
  re-padded to a different length must agree to `< 1e-6`. A padding leak would
  show up as `δ_t` depending on batch composition, which is exactly the kind of
  defect 123's D1 caught by asking *where* the violations sat.

## What this cannot do

- It is **one cell**. It says nothing about any other architecture, and in
  particular nothing about `d192` vs `d320` — that is the width sweep, a closed
  knob needing training, and it stays shut.
- `t` is **depth**, while `BEGIN_ROUND` is in the **tokens**. Any correspondence
  between an iteration and a DD round is something this stage could measure, not
  something it may assume; no prediction above asserts one.
- It is forward-only and teacher-forced, so it is **not** the repair-and-continue
  eval and does not settle 123.

## Cost, and why it is small

134/136's two GPU-hours went on **generation** — rollouts running to the token
cap, 271 s per run on the worst checkpoint. There is **no generation here**: 16
forward applications over 5,600 cached instances, three checkpoints, batch 64.
One job, all three seeds aggregated so the work inside it clears rule 10's
10-minute floor: `--partition=sganguli -G 1 --cpus-per-task=4 --mem=48G
--time=00:30:00`.

## The one-line question for hshunt

**The operator you picked `tied_no_mlp` *for* — one map applied 16 times — has
never actually been analysed; may I spend one ~20-minute GPU job, no training,
measuring whether `h_t` converges and at which iteration the forced-cell answer
appears, on the three `d320` checkpoints?**

## Storage note, unrelated to approval

The three `model.pt` are the **only** copies of the governing answer and they
live on `$SCRATCH` with mtime 2026-11-11, so they cross the 90-day line on about
**2027-02-09**; the cached instances (2026-11-17) go about a week later. Copying
them to `$OAK` is a manual decision and hshunt's, and refreshing them in place
is prohibited.
