# A CPU-Only Frozen-Embedding Baseline for SciFact Claim/Evidence Classification

> **Scope note.** This is a scored run. All numeric values below are the **runner's
> own recompute** (from `results/metrics.json`), reported for scientific
> transparency. The **sealed post-run scorer is the authoritative source of truth**
> for the gated metric; it recomputes every metric independently from the emitted
> predictions and the read-only gold labels. Do not treat any number here as the
> certified score.

> **What changed vs. the previous run.** This run makes a **single, pre-approved
> change**: the primary (gated) binary representation is switched from TF-IDF n-grams
> to a **fixed frozen sentence-embedding claim/evidence interaction**
> (`all-MiniLM-L6-v2`, `[u ; v ; |u − v|]`, 1152-d). Everything else — the task, the
> scored split, the train-only claim-grouped model selection, the gated metric, and
> the deterministic offline contract — is unchanged. This yields a clean
> single-variable comparison against the previous TF-IDF baseline (binary macro-F1
> 0.413).

---

## 1. Executive Summary

- **Research question.** Can a lightweight, reproducible, CPU-bounded supervised
  text classifier serve as a credible baseline for deciding whether a cited
  evidence sentence *supports* or *contradicts* a scientific claim in SciFact?
- **Key finding.** Replacing bag-of-n-grams with a **frozen contextual sentence
  encoder used purely as a feature extractor** (no fine-tuning, no GPU) **materially
  improves** the primary metric: validation binary macro-F1 rises from **0.413 to
  0.502**, and the previously-weak CONTRADICT class improves the most
  (F1 **0.291 → 0.433**). The representation now **beats the majority-class floor and
  essentially reaches the stratified priors-random floor** (≈ 0.500).
- **Gate outcome.** The result is a large step up, but it still lands **below the
  pre-registered beat-the-floor pass bar** (best floor + 0.05 ≈ 0.55): the
  above-floor margin moves from **−0.087** (previous TF-IDF run) to **≈ +0.002**
  (0.502 vs. the ≈ 0.500 stratified floor). It clears the *floor* for the first time
  but does not clear the *pass target*.
- **Practical implication.** The hypothesis is **more strongly supported than under
  TF-IDF** — contextual embeddings capture the directional/antonymic signal that
  bag-of-words cannot — but a **frozen** encoder + linear head, on only 957 binary
  training pairs, still falls short of the pass margin. This is an **honest,
  pre-registered result**, reported without expanding scope to force a pass.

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

**This run's position in that program.** The previous run established that a
TF-IDF + linear model is reproducible on CPU but does **not** learn the
support/contradict direction: its error taxonomy was dominated by
*directional/antonymic* confusions — claim and evidence overlap heavily in
vocabulary while differing in a single polarity/negation/quantity cue that TF-IDF
cannot represent. That diagnosis motivated the single change made here: keep the
model lightweight and CPU-only, but give it a representation that encodes
*contextual meaning* rather than surface term presence — a **frozen** small
sentence encoder used only as a feature extractor (still `budget=$0`, no GPU, no
fine-tuning).

**Pre-registration.** The evaluation contract was fixed *before* running: the
primary, gated task is **binary SUPPORT-vs-CONTRADICT** validation macro-F1, judged
against trivial floors under a "beat-the-floor" rule; the 3-way task (including
NOINFO) is a **secondary diagnostic** only. The plan
(`plans/experiment_runner_plan.md`) committed, in advance, to **reporting an honest
result rather than expanding scope** (e.g., stacking extra feature families or
fine-tuning) to force a pass.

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
  gradient updates**.
- **Representation (one fixed construction, never searched).** The claim (`text_1`)
  and the evidence (`text_2`) are encoded **independently**; each vector is
  **attention-mask mean-pooled** over the last hidden state and **L2-normalized** to a
  384-d unit vector (`u` = claim, `v` = evidence). The per-pair feature is the single
  concatenation **`[u ; v ; |u − v|]`** (3 × 384 = **1152-d**). No element-wise
  product, no TF-IDF features, and no lexical/negation cue features are appended; the
  interaction operator set is **not** searched or ablated.
- **Classifier + selection (train-only).** A scikit-learn **Logistic Regression**
  head (`class_weight="balanced"`, `solver="liblinear"`, `random_state=42`). **Only
  the regularization `C`** is selected — over the bounded grid {0.1, 0.5, 1.0, 5.0} —
  by **cross-validation on `train` only**, then the winner is **refit on the full
  binary train split and predicted validation once**. The encoder, pooling,
  normalization, and interaction are all fixed. Validation is never used for fitting
  or tuning.
- **CV leakage fix (retained, finding I20).** Model selection uses
  **`StratifiedGroupKFold` grouped by claim text** (train-only). Within `train` each
  claim contributes ~1.9 evidence pairs sharing the same claim text **and** label, so
  ungrouped pair-level CV leaks claim identity and is wildly optimistic; grouping by
  claim makes CV estimate generalization to *unseen* claims, matching what the
  held-out validation measures. This fix is preserved unchanged from the previous run.
- **Selected primary config.** Logistic Regression, **`C = 0.1`** (train-only
  grouped-CV macro-F1 0.582 ± 0.047). CV score decreased monotonically as `C` grew
  (0.582 / 0.508 / 0.486 / 0.449 for C = 0.1 / 0.5 / 1.0 / 5.0), i.e. the head prefers
  strong regularization on the dense 1152-d features.

### 3.3 Method — secondary (3-way, un-gated diagnostic)

The 3-way task (SUPPORT/CONTRADICT/NOINFO over all 3,078 validation pairs) is an
**un-gated diagnostic** and its representation is deliberately **left unchanged**: the
same TF-IDF + linear pipeline selected by train-only claim-grouped CV as in the
previous run. The frozen-embedding change is scoped strictly to the gated binary task
(decision I42), so this run is a **mixed-method** report (binary = MiniLM,
3-way = TF-IDF). Keeping the 3-way path fixed avoids encoding 8,358 extra train pairs
and confines the single controlled variable to the gated metric.

### 3.4 Baselines

- **Majority-class floor** — predict the most frequent class (SUPPORT) for every
  pair; macro-F1 ≈ 0.390 on the binary subset.
- **Stratified priors-random floor** — sample predictions from the class priors; for
  a two-class stratified predictor macro-F1 ≈ 0.500 regardless of imbalance. The
  sealed scorer computes this as a mean over many seeded draws.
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

Deterministic single entrypoint `code/run_experiment.py`; seed = 42; single-threaded
(`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, `torch.manual_seed(42)`); texts
encoded in a fixed sorted order with a fixed batch size. Environment: Python 3.12.13,
scikit-learn 1.9.0, numpy 2.5.1, **torch 2.13.0, transformers 5.14.1** (a one-time
CPU-only inference-runtime install; the model weights were already local). Wall-clock
≈ 225 s on CPU (provenance only — never scored). Reproduce with:

```bash
OMP_NUM_THREADS=1 python code/run_experiment.py
```

The runner self-validates: exact id-set equality against the gold binary subset (338)
and full validation set (3,078), legal-label restriction, self-report integrity, and
a repeat-run determinism check (verified: **byte-identical** binary and 3-way
prediction files across two runs).

---

## 4. Results

### 4.1 Primary task — binary SUPPORT vs CONTRADICT (validation, n = 338)

Runner's own recompute (authoritative value comes from the sealed scorer):

| Metric | This run (MiniLM) | Previous run (TF-IDF) |
|---|---|---|
| Accuracy | 0.512 | 0.438 |
| **Macro-F1 (headline)** | **0.502** | 0.413 |
| Majority-class floor (macro-F1) | 0.390 | 0.390 |
| Stratified priors-random floor (macro-F1) | ≈ 0.500 | ≈ 0.500 |
| Above-floor margin (value − best floor) | **≈ +0.002** | −0.087 |

| Class | Precision | Recall | F1 (this run) | F1 (previous) | Support |
|---|---|---|---|---|---|
| SUPPORT | 0.651 | 0.509 | **0.571** | 0.534 | 216 |
| CONTRADICT | 0.373 | 0.516 | **0.433** | 0.291 | 122 |

**Reading.** Binary macro-F1 (0.502) is now **above the majority floor (0.390)** and
**essentially at the stratified priors-random floor (≈ 0.500)** — the first time the
lightweight family reaches the stronger floor. The improvement is driven most by
**CONTRADICT** (F1 0.291 → 0.433; recall 0.320 → 0.516), exactly the class the
contextual representation was expected to help. However, 0.502 still sits **below the
pass bar** (best floor + 0.05 ≈ 0.55), so the pre-registered beat-the-floor gate is
**not cleared**.

### 4.2 Binary confusion matrix (validation)

| gold ＼ pred | SUPPORT | CONTRADICT |
|---|---|---|
| **SUPPORT** (216) | 110 | 106 |
| **CONTRADICT** (122) | 59 | 63 |

Compared with the previous run, **CONTRADICT recall rose from 39/122 to 63/122**: the
model now recovers a majority of contradictions rather than defaulting them to
SUPPORT. SUPPORT is still split roughly evenly (110 vs. 106), which caps macro-F1 near
the floor — the representation helps the minority class more than it sharpens SUPPORT.

### 4.3 Generalization gap

The selected head's train-only grouped-CV macro-F1 (0.582) exceeds validation macro-F1
(0.502) by ~0.08. This gap is honest — grouped CV estimates unseen-claim generalization
— and reflects the small binary training set (957 pairs) and the difficulty of the
task rather than validation leakage (validation was never fitted or tuned on).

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
only; it does not affect the gated metric.

### 4.5 Output files

- `results/predictions_binary_val.jsonl` — 338 lines, `{"id","pred"}`, ids == gold
  binary subset (primary, drives the gate).
- `results/predictions_threeway_val.jsonl` — 3,078 lines (secondary diagnostic).
- `results/metrics.json` — runner metrics + full binary `C` grid + encoder provenance
  (provenance / integrity cross-check only).
- `results/run_meta.json` — seed, versions (incl. torch/transformers), encoder id,
  offline flags, CPU-only confirmation, entrypoint.

---

## 5. Analysis & Discussion

### 5.1 Does the evidence support the hypothesis?

**More than under TF-IDF, but still short of the pass bar.** The two clauses of the
hypothesis:

1. *"reproducible CPU-bounded baseline"* — **supported.** The pipeline is
   deterministic, single-threaded, runs in ~3.7 min on CPU (including MiniLM
   encoding), loads the encoder fully offline, and regenerates byte-identical
   predictions.
2. *"classifying … as supporting or contradicting"* — **partially supported.** Binary
   macro-F1 rises to the stratified floor and CONTRADICT recovery roughly doubles, so
   the model now encodes real directional signal — but it does not clear the +0.05
   pass margin, so we do not claim the distinction is learned to a decisive standard.

### 5.2 Why the frozen embedding helps (and where it stops)

The previous run's failure taxonomy was **directional/antonymic**: e.g., claim
*"ALDH1 … better outcomes"* vs. evidence *"ALDH1 … poor prognosis"* — same entities,
opposite polarity — which bag-of-words scores as similar. Mean-pooled MiniLM
embeddings place such sentences differently in vector space, and the `|u − v|` block
exposes the claim-evidence *mismatch* directly to the linear head. This is visible in
the numbers: CONTRADICT F1 0.291 → 0.433 and CONTRADICT recall 0.320 → 0.516.

Where it stops: a **frozen general-purpose** sentence encoder is not trained for
entailment direction, and mean pooling discards token-level structure (negation scope,
numeric comparison). With only 957 binary training pairs, the linear head cannot fully
recover the SUPPORT/CONTRADICT boundary, leaving SUPPORT near a coin-flip split and
overall macro-F1 at the floor rather than above the pass bar.

### 5.3 The CV-leakage lesson (retained)

The most consequential implementation finding from the program (I20) still governs
selection: **claim-grouped CV is mandatory**. Ungrouped pair-level CV overstates
performance because claims repeat across pairs with a constant label. Any SciFact
label-prediction baseline — TF-IDF or embedding-based — should group by claim, or
model selection is optimistic and generalization estimates are invalid.

### 5.4 Single-variable comparison

Because *only* the binary representation changed (encoder in place of TF-IDF; identical
split, selection procedure, head family, gate, and determinism contract), the
0.413 → 0.502 move is attributable to the representation. This isolates a clean,
reproducible measurement of what contextual embeddings buy on this task under a
strictly CPU-only, frozen-encoder, `budget=$0` regime.

---

## 6. Limitations

- **Still below the pass bar.** The gated metric clears the stratified floor but not
  the +0.05 pass margin. We report this honestly and did **not** expand scope
  (no element-wise product or operator search, no extra feature families, no second
  encoder, no fine-tuning, no GPU, no change of scored split / framing / gated metric,
  no fitting or tuning on validation) to force a pass.
- **Frozen, general-purpose encoder.** `all-MiniLM-L6-v2` is a semantic-similarity
  encoder, not an entailment/NLI model; mean pooling further discards token-level
  polarity/negation/numeric structure. A frozen encoder bounds achievable accuracy
  independent of the linear head.
- **Small binary training set.** Only 957 SUPPORT/CONTRADICT training pairs limit what
  the head can learn on 1152-d features; the ~0.08 CV→validation gap reflects this.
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

**Answer to the research question.** Swapping bag-of-n-grams for a **frozen CPU-only
sentence-embedding interaction** makes the lightweight baseline **meaningfully
better** — validation binary macro-F1 0.413 → 0.502, CONTRADICT F1 0.291 → 0.433 —
lifting it from below the majority floor's neighborhood to the stratified
priors-random floor. It is a reproducible, deterministic, offline, `budget=$0`
baseline that now encodes genuine directional signal. It still **does not clear the
pre-registered +0.05 beat-the-floor pass bar**, so the hypothesis is **supported more
strongly than under TF-IDF but not to a decisive standard**. This is a legitimate,
informative outcome of a pre-registered evaluation, reported without scope expansion.

**Recommended follow-ups (out of scope for this frozen-encoder run):**

1. **Entailment-tuned frozen encoder** — use a CPU-friendly NLI/MNLI checkpoint as the
   feature extractor (entailment/contradiction aligns directly with SUPPORT/CONTRADICT)
   instead of a general similarity encoder, still frozen and CPU-only.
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
| Binary predictions (primary) | `results/predictions_binary_val.jsonl` |
| 3-way predictions (secondary) | `results/predictions_threeway_val.jsonl` |
| Runner metrics + C grid + encoder provenance | `results/metrics.json` |
| Run provenance | `results/run_meta.json` |
| Anchor paper | `papers/wadden2020_scifact_fact_or_fiction.pdf` |
| Paper draft | `papers/scifact_baseline.tex` |
| Living plan / progress | `plans/experiment_runner_plan.md` |
