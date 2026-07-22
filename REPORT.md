# A CPU-Only Frozen-Embedding Baseline for SciFact Claim/Evidence Classification

> **Scope note.** This is a scored run. All numeric values below are the **runner's
> own recompute** (from `results/metrics.json`), reported for scientific
> transparency. The **sealed post-run scorer is the authoritative source of truth**
> for the gated metric; it recomputes every metric independently from the emitted
> predictions and the read-only gold labels. Do not treat any number here as the
> certified score.

> **What changed vs. the previous run.** This run makes a **single, pre-approved,
> single-variable change** to the accepted frozen-MiniLM node: it **extends the
> train-only regularization grid** for the binary logistic-regression head
> *downward* below the previous winner, from `C ∈ {0.1, 0.5, 1.0, 5.0}` to
> `C ∈ {0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 5.0}`. Everything else — the frozen
> `all-MiniLM-L6-v2` `[u ; v ; |u − v|]` (1152-d) representation, the head family
> (`class_weight="balanced"`, default 0.5 threshold, no feature scaling), the
> claim-grouped train-only selection *rule*, the scored split, the gated metric, and
> the deterministic offline contract — is held **byte-for-byte fixed**. The motivation
> was pre-registered: on the previous grid the winner sat at the smallest value
> (`C = 0.1`) with grouped-CV macro-F1 rising monotonically as `C` shrank
> (0.582 / 0.508 / 0.486 / 0.449), so the optimum plausibly lay below the grid
> boundary. This yields a clean single-variable comparison against the fixed-grid
> MiniLM node (binary macro-F1 0.502).

---

## 1. Executive Summary

- **Research question.** Can a lightweight, reproducible, CPU-bounded supervised
  text classifier serve as a credible baseline for deciding whether a cited
  evidence sentence *supports* or *contradicts* a scientific claim in SciFact?
- **Key finding.** Extending the regularization grid downward lets claim-grouped CV
  select a **more strongly regularized head (`C = 0.02`, interior of the new grid,
  not the boundary)**, and this **modestly improves** the primary metric: validation
  binary macro-F1 rises from **0.502 to 0.512**, with both classes improving
  (CONTRADICT F1 0.433 → 0.445, SUPPORT F1 0.571 → 0.578). The selected head is
  **non-degenerate** — it predicts both classes in near-balance (170 CONTRADICT /
  168 SUPPORT), not a collapsed near-constant predictor.
- **Grid behaviour (pre-registered check).** The extended CV curve **turns over
  inside the grid**: it peaks at `C = 0.02` (0.608) and *falls* at the new smallest
  value `C = 0.01` (0.606). The winner is therefore **not at the grid boundary**, so
  the pre-registered "no adaptive re-extension" stop rule is satisfied cleanly — there
  is no evidence the optimum lies still lower.
- **Gate outcome.** The result remains **below the pre-registered beat-the-floor pass
  bar** (best floor + 0.05 ≈ 0.55): the above-floor margin moves from **≈ +0.002**
  (fixed-grid node) to **≈ +0.012** (0.512 vs. the ≈ 0.500 stratified floor). It
  clears both trivial floors but not the pass target.
- **Practical implication.** The single controlled variable behaves exactly as the
  pre-registration predicted (a smaller `C` was available and helps a little), but the
  gain is **small** and does not change the qualitative conclusion: a **frozen**
  encoder + linear head, on only 957 binary training pairs, encodes genuine
  directional signal yet still falls short of the pass margin. This is an **honest,
  pre-registered, single-variable result**, reported without expanding scope to force
  a pass.

---

## 2. Research Question & Motivation

**Hypothesis (verbatim from the task).** *Lightweight supervised text classifiers
can provide a reproducible CPU-bounded baseline for classifying SciFact
claim/evidence pairs as supporting or contradicting a scientific claim.*

**Why it matters.** Scientific claim verification (Wadden et al., 2020) normally
relies on fine-tuned transformers (SciBERT, BioMedRoBERTa, RoBERTa-large) that
demand GPUs and are expensive to reproduce. The SciFact paper reports rich
transformer results but **no lightweight, CPU-only reference point** for its
label-prediction kernel. A cheap, deterministic baseline gives downstream work a
reproducible floor and quantifies how much of the task is solvable without
GPU-scale fine-tuning.

**This run's position in that program.** The program has moved in disciplined,
single-variable steps:

1. A **TF-IDF + linear** baseline was reproducible on CPU but did **not** learn the
   support/contradict direction (binary macro-F1 0.413); its errors were dominated by
   *directional/antonymic* confusions that bag-of-words cannot represent.
2. Swapping only the representation to a **frozen `all-MiniLM-L6-v2` interaction**
   `[u ; v ; |u − v|]` lifted binary macro-F1 to **0.502** and roughly doubled
   CONTRADICT recovery — the accepted frontier node this run builds on.
3. **This run** isolates one further variable: on that fixed node, it **extends the
   `C` grid downward**. The fixed-grid selection had landed at the grid's smallest
   value with CV rising as `C` fell, so a lower `C` might have been preferable but was
   simply not in the grid. Adding `{0.01, 0.02, 0.05}` tests exactly that, with the
   selection *rule* unchanged.

**Pre-registration.** The evaluation contract was fixed *before* running: the
primary, gated task is **binary SUPPORT-vs-CONTRADICT** validation macro-F1, judged
against trivial floors under a "beat-the-floor" rule; the 3-way task (including
NOINFO) is a **secondary diagnostic** only. The plan
(`plans/experiment_runner_plan.md`) additionally pre-registered, for this attempt: a
**single fixed bounded** downward extension (no adaptive grid-chasing if the new
smallest value were to win), and a **confusion-matrix degeneracy diagnostic** so a
boundary or near-constant small-`C` outcome would be reported honestly rather than
worked around. The plan committed, in advance, to **reporting an honest result rather
than expanding scope** (no feature scaling, no `class_weight`/threshold search, no
extra feature families, no second encoder) to force a pass.

---

## 3. Experimental Setup

### 3.1 Data

- **Dataset.** SciFact label-prediction pairs via the Hugging Face `bigbio/scifact`
  port, materialized read-only at `datasets/scifact_labelprediction/data` and
  reloaded with `datasets.load_from_disk`.
- **Schema.** `id` (unique join key), `document_id`, `text_1` (claim),
  `text_2` (evidence sentence), `label ∈ {SUPPORT, CONTRADICT, NOINFO}`.
- **Splits.** `train` = 8,358 pairs, `validation` = 3,078 pairs. **There is no test
  split** — SciFact's test labels are withheld upstream — so **validation is the
  held-out scored split** (fitting is done on `train` only).
- **Class imbalance.** NOINFO dominates (~89% of pairs). The evidence-bearing binary
  subset (SUPPORT or CONTRADICT) is small: **957 train** (616 SUPPORT / 341
  CONTRADICT) and **338 validation** (216 SUPPORT / 122 CONTRADICT) pairs.

### 3.2 Method — primary (binary, gated)

- **Encoder (fixed, frozen, offline).** `sentence-transformers/all-MiniLM-L6-v2`
  (a 22M-parameter, 384-dim sentence encoder), loaded **strictly offline** from the
  local Hugging Face cache (`local_files_only=True`, `HF_HUB_OFFLINE=1`,
  `TRANSFORMERS_OFFLINE=1`; **no weight download**). It is loaded via `transformers`
  `AutoTokenizer`/`AutoModel` and mean-pooled **manually** — the `sentence_transformers`
  wrapper is broken in this environment (an `ImportError` from `datasets`), so the
  checkpoint is driven directly. The encoder runs on **CPU in `eval()` mode under
  `torch.no_grad()`**; it is a **pure feature extractor** with **no fine-tuning and no
  gradient updates**. Unchanged from the frontier node.
- **Representation (one fixed construction, never searched).** The claim (`text_1`)
  and the evidence (`text_2`) are encoded **independently**; each vector is
  **attention-mask mean-pooled** over the last hidden state and **L2-normalized** to a
  384-d unit vector (`u` = claim, `v` = evidence). The per-pair feature is the single
  concatenation **`[u ; v ; |u − v|]`** (3 × 384 = **1152-d**). No element-wise
  product, no TF-IDF features, and no lexical/negation cue features are appended; the
  interaction operator set is **not** searched or ablated. Unchanged from the frontier
  node.
- **Classifier + selection (train-only).** A scikit-learn **Logistic Regression**
  head (`class_weight="balanced"`, `solver="liblinear"`, `random_state=42`). **Only
  the regularization `C`** is selected. **This run's single controlled change** is the
  grid over which `C` is searched: extended downward from `{0.1, 0.5, 1.0, 5.0}` to
  **`{0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 5.0}`**. The selection procedure is otherwise
  identical: CV on `train` only, then the winner is **refit on the full binary train
  split and predicted validation once**. The encoder, pooling, normalization,
  interaction, `class_weight`, and the default 0.5 decision threshold are all fixed;
  no feature scaling was added. Validation is never used for fitting or tuning.
- **CV leakage fix (retained, finding I20).** Model selection uses
  **`StratifiedGroupKFold` grouped by claim text** (train-only). Within `train` each
  claim contributes ~1.9 evidence pairs sharing the same claim text **and** label, so
  ungrouped pair-level CV leaks claim identity and is wildly optimistic; grouping by
  claim makes CV estimate generalization to *unseen* claims, matching what the
  held-out validation measures. This fix is preserved unchanged.
- **Selected primary config.** Logistic Regression, **`C = 0.02`** (train-only
  grouped-CV macro-F1 **0.608 ± 0.054**). The full extended-grid CV curve (Table in
  §4.2) **rises to a peak at `C = 0.02` and then declines on both sides**, so the
  selected value is an **interior optimum**, not a grid-boundary artifact.

### 3.3 Method — secondary (3-way, un-gated diagnostic)

The 3-way task (SUPPORT/CONTRADICT/NOINFO over all 3,078 validation pairs) is an
**un-gated diagnostic** and its representation is deliberately **left unchanged**: the
same TF-IDF + linear pipeline selected by train-only claim-grouped CV as in prior
runs. The frozen-embedding change is scoped strictly to the gated binary task
(decision I42), so this run is a **mixed-method** report (binary = MiniLM,
3-way = TF-IDF). Keeping the 3-way path fixed confines the single controlled variable
to the gated metric; its predictions are expected identical to the parent run.

### 3.4 Baselines and reference points

- **Majority-class floor** — predict the most frequent class (SUPPORT) for every
  pair; macro-F1 ≈ 0.390 on the binary subset.
- **Stratified priors-random floor** — sample predictions from the class priors; for
  a two-class stratified predictor macro-F1 ≈ 0.500 regardless of imbalance. The
  sealed scorer computes this as a mean over many seeded draws.
- **Fixed-grid MiniLM node (the single-variable comparison point).** The accepted
  frontier node with `C` selected over `{0.1, 0.5, 1.0, 5.0}`: `C = 0.1`, validation
  binary macro-F1 **0.502**. This run changes exactly one thing relative to it.
- **External context anchors (not thresholds for this baseline).** Wadden et al.
  (2020), Table 3, 3-way dev accuracy given gold rationales: claim-only 44.5,
  abstract-only 53.3, SciBERT 69.2, BioMedRoBERTa 71.7, RoBERTa-large 75.7. These are
  **GPU transformer** results, reported only as context — **not** a bar the
  lightweight/frozen baseline was expected to meet.

### 3.5 Evaluation Metrics

Accuracy, **macro-F1 (headline)**, and per-class precision/recall/F1. Macro-F1 is the
headline because accuracy is trivially gamed under heavy imbalance (an always-NOINFO
3-way predictor scores ~0.89 accuracy but ~0.31 macro-F1).

### 3.6 Reproducibility

Deterministic single entrypoint `code/run_experiment.py` (contract alias
`code/<entrypoint>.py` delegates to it); seed = 42; single-threaded
(`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, `torch.manual_seed(42)`); texts
encoded in a fixed sorted order with a fixed batch size. Environment: Python 3.12.13,
scikit-learn 1.9.0, numpy 2.5.1, **torch 2.13.0, transformers 5.14.1** (no new install
this run; the model weights were already local). Wall-clock ≈ 215–223 s on CPU
(provenance only — never scored). Reproduce with:

```bash
OMP_NUM_THREADS=1 python code/run_experiment.py
```

The runner self-validates: exact id-set equality against the gold binary subset (338)
and full validation set (3,078), legal-label restriction, self-report integrity, and
a repeat-run determinism check. **Determinism was verified this run: two independent
runs produced byte-identical binary and 3-way prediction files and an identical
recomputed macro-F1 (0.51166…).**

---

## 4. Results

### 4.1 Primary task — binary SUPPORT vs CONTRADICT (validation, n = 338)

Runner's own recompute (authoritative value comes from the sealed scorer):

| Metric | This run (extended `C` grid, `C=0.02`) | Fixed-grid MiniLM node (`C=0.1`) |
|---|---|---|
| Accuracy | 0.521 | 0.512 |
| **Macro-F1 (headline)** | **0.512** | 0.502 |
| Majority-class floor (macro-F1) | 0.390 | 0.390 |
| Stratified priors-random floor (macro-F1) | ≈ 0.500 | ≈ 0.500 |
| Above-floor margin (value − best floor) | **≈ +0.012** | ≈ +0.002 |

| Class | Precision | Recall | F1 (this run) | F1 (fixed-grid node) | Support |
|---|---|---|---|---|---|
| SUPPORT | 0.661 | 0.514 | **0.578** | 0.571 | 216 |
| CONTRADICT | 0.382 | 0.533 | **0.445** | 0.433 | 122 |

**Reading.** Extending the grid moved the selected head from `C = 0.1` to a more
strongly regularized `C = 0.02`, and validation binary macro-F1 improved modestly
(0.502 → 0.512). Both classes improved slightly, with CONTRADICT recall the largest
mover (57/122 → 65/122). The value is **above the majority floor (0.390)** and now
**a little above the stratified priors-random floor (≈ 0.500)**, but still **below the
pass bar** (best floor + 0.05 ≈ 0.55), so the pre-registered beat-the-floor gate is
**not cleared**.

### 4.2 Extended `C` grid — train-only grouped-CV curve (selection evidence)

Mean ± std macro-F1 under `StratifiedGroupKFold(n_splits=5)` grouped by claim, on
`train` only. The three **new** points below the previous boundary are marked ★.

| `C` | grouped-CV macro-F1 | note |
|---|---|---|
| ★ 0.01 | 0.606 ± 0.058 | new smallest value — **lower than 0.02** |
| ★ **0.02** | **0.608 ± 0.054** | **selected (interior peak)** |
| ★ 0.05 | 0.593 ± 0.047 | new |
| 0.10 | 0.582 ± 0.047 | previous winner |
| 0.50 | 0.508 ± 0.034 | |
| 1.00 | 0.486 ± 0.038 | |
| 5.00 | 0.449 ± 0.061 | |

**Reading (pre-registered boundary check).** The curve is **unimodal with an interior
maximum at `C = 0.02`**: it rises from `C = 0.1` down to `C = 0.02`, then *turns over*
at `C = 0.01`. The winner is therefore **not** at the grid boundary, so the
pre-registered "single fixed bounded grid, no adaptive re-extension" rule (I55) is
satisfied without ambiguity — there is no signal that a still-smaller `C` would help.

### 4.3 Binary confusion matrix (validation) — degeneracy check

Rows = gold, columns = predicted (order: CONTRADICT, SUPPORT):

| gold ＼ pred | CONTRADICT | SUPPORT |
|---|---|---|
| **CONTRADICT** (122) | 65 | 57 |
| **SUPPORT** (216) | 105 | 111 |

Predicted-label counts: **170 CONTRADICT / 168 SUPPORT** →
`is_constant_predictor = false`. The strongly-regularized `C = 0.02` head is **not**
degenerate: it predicts both classes in near-balance rather than collapsing to a
single label. CONTRADICT recall is a majority (65/122 ≈ 0.53); SUPPORT remains split
roughly evenly (111 vs. 105), which is what caps macro-F1 near the floor — the head
recovers the minority class but does not sharpen SUPPORT.

### 4.4 Secondary diagnostic — 3-way (validation, n = 3,078; unchanged TF-IDF)

| Metric | Value |
|---|---|
| Accuracy | 0.848 |
| Macro-F1 | 0.383 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| NOINFO | 0.948 | 0.936 | 0.942 | 2,740 |
| SUPPORT | 0.162 | 0.176 | 0.169 | 216 |
| CONTRADICT | 0.037 | 0.041 | 0.039 | 122 |

High accuracy is an artifact of the ~89% NOINFO prior. This path is the **unchanged
TF-IDF diagnostic** (not the MiniLM representation) and is reported for continuity
only; it is un-gated and identical to the parent run. Selected 3-way config:
`logreg | claim+evidence | word(1,2) | C=5.0 | balanced` (grouped-CV macro-F1 0.428).

### 4.5 Output files

- `results/predictions_binary_val.jsonl` — 338 lines, `{"id","pred"}`, ids == gold
  binary subset (primary, drives the gate).
- `results/predictions_threeway_val.jsonl` — 3,078 lines (secondary diagnostic).
- `results/metrics.json` — runner metrics + full extended binary `C` grid + confusion
  matrix + encoder provenance (provenance / integrity cross-check only).
- `results/run_meta.json` — seed, versions (incl. torch/transformers), encoder id,
  offline flags, CPU-only confirmation, entrypoint.

---

## 5. Analysis & Discussion

### 5.1 Does the evidence support the hypothesis?

**Yes for reproducibility; partially for the classification claim, marginally more so
than the fixed-grid node.** The two clauses of the hypothesis:

1. *"reproducible CPU-bounded baseline"* — **supported.** The pipeline is
   deterministic, single-threaded, runs in ~3.6 min on CPU (including MiniLM
   encoding), loads the encoder fully offline, and regenerates byte-identical
   predictions across repeated runs.
2. *"classifying … as supporting or contradicting"* — **partially supported.** Binary
   macro-F1 (0.512) sits just above the stratified floor and CONTRADICT is recovered
   at majority recall, so the model encodes real directional signal — but it does not
   clear the +0.05 pass margin, so we do not claim the distinction is learned to a
   decisive standard.

### 5.2 What the single controlled variable bought

The pre-registered hypothesis for *this* attempt was mechanical and specific: the
fixed-grid selection had bottomed out at the grid's smallest `C` with CV still rising,
so a lower `C` was plausibly preferable but unavailable. Extending the grid confirmed
this **directionally** — grouped-CV did prefer a smaller `C` (0.02 over 0.1) — and the
validation metric moved in the same direction (+0.010 macro-F1). Crucially, the CV
curve **turned over at `C = 0.01`**, so the improvement is a genuine interior optimum,
not an unbounded slide toward a degenerate over-regularized head. The confusion-matrix
diagnostic confirms the selected head predicts both classes; strong regularization
here **balances** the head rather than collapsing it. The size of the gain is small,
which is itself informative: the fixed-grid node was already near the best this
representation and head family can do under claim-grouped selection.

### 5.3 Why the frozen embedding helps (and where it stops)

The TF-IDF era's failure taxonomy was **directional/antonymic**: e.g., claim
*"ALDH1 … better outcomes"* vs. evidence *"ALDH1 … poor prognosis"* — same entities,
opposite polarity — which bag-of-words scores as similar. Mean-pooled MiniLM
embeddings place such sentences differently in vector space, and the `|u − v|` block
exposes the claim-evidence *mismatch* directly to the linear head. This is why the
frozen-embedding node reached 0.502 and CONTRADICT recovery roughly doubled versus
TF-IDF. Where it stops: a **frozen general-purpose** sentence encoder is not trained
for entailment direction, and mean pooling discards token-level structure (negation
scope, numeric comparison). With only 957 binary training pairs, the linear head —
even at its CV-optimal `C` — cannot fully recover the SUPPORT/CONTRADICT boundary,
leaving SUPPORT near a coin-flip split and overall macro-F1 near the floor rather than
above the pass bar. Tuning `C` cannot move past that representational ceiling; it only
finds the best operating point on it.

### 5.4 The CV-leakage lesson (retained)

The most consequential implementation finding from the program (I20) still governs
selection: **claim-grouped CV is mandatory**. Ungrouped pair-level CV overstates
performance because claims repeat across pairs with a constant label. Any SciFact
label-prediction baseline — TF-IDF or embedding-based — should group by claim, or
model selection is optimistic and generalization estimates are invalid.

### 5.5 Single-variable comparison and generalization gap

Because *only* the `C` grid changed (identical representation, split, selection rule,
head family, threshold, gate, and determinism contract), the 0.502 → 0.512 move is
attributable to selecting a smaller `C`. The selected head's train-only grouped-CV
macro-F1 (0.608) exceeds validation macro-F1 (0.512) by ~0.10 — a slightly larger
CV→validation gap than the fixed-grid node's ~0.08, consistent with a smaller `C`
fitting the claim-grouped folds a little better than it generalizes to the held-out
validation claims. The gap is honest (grouped CV estimates unseen-claim
generalization) and reflects the small binary training set (957 pairs) rather than
validation leakage (validation was never fitted or tuned on).

---

## 6. Limitations

- **Still below the pass bar.** The gated metric clears both trivial floors but not
  the +0.05 pass margin. We report this honestly and did **not** expand scope
  (no feature scaling, no `class_weight`/threshold search, no element-wise product or
  operator search, no extra feature families, no second encoder, no fine-tuning, no
  GPU, no change of scored split / framing / gated metric, no fitting or tuning on
  validation, **and no adaptive re-extension of the grid**) to force a pass.
- **Small, mechanical improvement.** The single-variable change yielded ~+0.010
  macro-F1 — real and in the pre-registered direction, but not a qualitative shift.
  The representation and head family appear near their achievable ceiling under
  claim-grouped selection.
- **Frozen, general-purpose encoder.** `all-MiniLM-L6-v2` is a semantic-similarity
  encoder, not an entailment/NLI model; mean pooling further discards token-level
  polarity/negation/numeric structure. A frozen encoder bounds achievable accuracy
  independent of the head's regularization.
- **Small binary training set.** Only 957 SUPPORT/CONTRADICT training pairs limit what
  the head can learn on 1152-d features; the ~0.10 CV→validation gap reflects this.
- **Severe class imbalance.** NOINFO ~89% at the pair level makes 3-way accuracy
  misleading (hence macro-F1 headline); the binary minority class (CONTRADICT, 122 val
  pairs) is small, so per-class metrics are high-variance.
- **Mixed-method diagnostic.** The 3-way path is the **unchanged TF-IDF** pipeline, not
  the MiniLM representation; the two tasks are therefore not directly comparable, and
  the 3-way numbers are continuity diagnostics only (un-gated).
- **No held-out test split.** SciFact test labels are withheld, so **validation doubles
  as the scored split and the indirect model-selection target**. Although selection
  used train-only grouped CV (validation never fitted/tuned), validation is not a
  pristine, never-observed test set; results should be read with that caveat.
- **Reproducibility scope.** Determinism verified in this environment (fixed seed,
  single thread, offline encoder, pinned versions); different BLAS/torch builds could
  shift low-order digits without changing the qualitative conclusion.

---

## 7. Conclusions & Next Steps

**Answer to the research question.** On the frozen CPU-only sentence-embedding
baseline, extending the regularization grid downward lets claim-grouped CV select a
better-regularized head (`C = 0.02`, an interior optimum) and **modestly improves**
validation binary macro-F1 (0.502 → 0.512), with a non-degenerate predictor and a
clean, unimodal CV curve. The baseline is reproducible, deterministic, offline, and
`budget=$0`, and it now encodes genuine directional signal above both trivial floors.
It still **does not clear the pre-registered +0.05 beat-the-floor pass bar**, so the
hypothesis is **supported for reproducibility and partially for classification, with
the frozen encoder + linear head near its achievable ceiling on this task**. This is a
legitimate, informative, pre-registered single-variable outcome, reported without
scope expansion.

**Recommended follow-ups (out of scope for this run):**

1. **Entailment-tuned frozen encoder** — use a CPU-friendly NLI/MNLI checkpoint as the
   feature extractor (entailment/contradiction aligns directly with SUPPORT/CONTRADICT)
   instead of a general similarity encoder, still frozen and CPU-only. This targets the
   representational ceiling that `C`-tuning cannot move past.
2. **Richer pooling** — mean+max or CLS pooling, or lightweight token-level
   negation/numeric features alongside the embedding, to recover structure mean pooling
   discards.
3. **Data augmentation / transfer** — leverage FEVER or NLI data (as Wadden et al. do)
   to compensate for the tiny 957-pair binary train set.
4. **Consistent representation across tasks** — apply the frozen-embedding
   representation to the 3-way diagnostic as well, for a like-for-like comparison.
5. **Claim-grouped evaluation as standard practice** and a **claim-disjoint internal
   test split** carved from train, so future comparisons do not use validation as both
   selection target and scored set.

---

### Reproduction pointers

| Artifact | Path |
|---|---|
| Entrypoint (deterministic) | `code/run_experiment.py` |
| Contract alias (delegates to entrypoint) | `code/<entrypoint>.py` |
| Binary predictions (primary) | `results/predictions_binary_val.jsonl` |
| 3-way predictions (secondary) | `results/predictions_threeway_val.jsonl` |
| Runner metrics + extended C grid + encoder provenance | `results/metrics.json` |
| Run provenance | `results/run_meta.json` |
| Anchor paper | `papers/wadden2020_scifact_fact_or_fiction.pdf` |
| Paper draft | `papers/scifact_baseline.tex` |
| Living plan / progress | `plans/experiment_runner_plan.md` |
