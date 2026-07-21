# A Lightweight CPU-Only TF-IDF + Linear Baseline for SciFact Claim/Evidence Classification

> **Scope note.** This is a scored run. All numeric values below are the **runner's
> own recompute** (from `results/metrics.json`), reported for scientific
> transparency. The **sealed post-run scorer is the authoritative source of truth**
> for the gated metric; it recomputes every metric independently from the emitted
> predictions and the read-only gold labels. Do not treat any number here as the
> certified score.

---

## 1. Executive Summary

- **Research question.** Can a lightweight, reproducible, CPU-bounded supervised
  text classifier serve as a credible baseline for deciding whether a cited
  evidence sentence *supports* or *contradicts* a scientific claim in SciFact?
- **Key finding.** A carefully-tuned TF-IDF + linear (logistic-regression) pipeline
  is fully reproducible on CPU and **beats the constant majority-class floor**, but
  it **does not** demonstrate genuine SUPPORT-vs-CONTRADICT learning: its validation
  binary macro-F1 sits **below a stratified priors-random floor**, and its error
  structure is close to symmetric confusion between the two classes.
- **Practical implication.** The hypothesis is only **weakly supported**. A bag-of-
  n-grams representation captures topic/lexical signal but not the *directional
  entailment* (support vs. refute) that this task actually requires. This is an
  **honest, pre-registered negative result**, not an implementation failure.

---

## 2. Research Question & Motivation

**Hypothesis (verbatim from the task).** *Lightweight supervised text classifiers
can provide a reproducible CPU-bounded baseline for classifying SciFact
claim/evidence pairs as supporting or contradicting a scientific claim.*

**Why it matters.** Scientific claim verification (Wadden et al., 2020) normally
relies on fine-tuned transformers (SciBERT, BioMedRoBERTa, RoBERTa-large) that
demand GPUs and are expensive to reproduce. The SciFact paper reports rich
transformer results but **no lightweight, CPU-only reference point** for its
label-prediction kernel. A cheap, deterministic classical-ML baseline would give
downstream work a reproducible floor and quantify how much of the task is solvable
by surface lexical features alone.

**Gap filled.** We isolate the SciFact `LABELPREDICTION` kernel — given a
(claim, evidence-sentence) pair, predict the relation label — and ask how far a
TF-IDF + linear model gets under a strict `budget=$0`, CPU-only, deterministic
protocol. The answer is itself informative: it bounds the difficulty of the task
for non-contextual representations.

**Pre-registration.** The evaluation contract was fixed *before* running: the
primary, gated task is **binary SUPPORT-vs-CONTRADICT** validation macro-F1, judged
against trivial floors under a "beat-the-floor" rule; the 3-way task (including
NOINFO) is a **secondary diagnostic** only. The plan (`plans/experiment_runner_plan.md`)
committed, in advance, to **reporting an honest below-floor result rather than
expanding scope** (e.g., to transformers) to force a pass.

---

## 3. Experimental Setup

### 3.1 Data

- **Dataset.** SciFact label-prediction pairs via the Hugging Face `bigbio/scifact`
  port (config `scifact_labelprediction_bigbio_pairs`), materialized read-only at
  `datasets/scifact_labelprediction/data` and reloaded with
  `datasets.load_from_disk`.
- **Schema.** `id` (unique join key), `document_id`, `text_1` (claim),
  `text_2` (evidence sentence), `label ∈ {SUPPORT, CONTRADICT, NOINFO}`.
- **Splits.** `train` = 8,358 pairs, `validation` = 3,078 pairs. **There is no test
  split** — SciFact's test labels are withheld upstream — so **validation is the
  held-out scored split** (fitting is done on `train` only).
- **Class imbalance.** NOINFO dominates (~89% of pairs). The evidence-bearing binary
  subset (SUPPORT or CONTRADICT) is small: **957 train** (616 SUPPORT / 341
  CONTRADICT) and **338 validation** (216 SUPPORT / 122 CONTRADICT) pairs.

### 3.2 Method

- **Representation.** `TfidfVectorizer` (`sublinear_tf=True`, `min_df=2`, unicode
  accent stripping). Three vectorizer variants were searched: word 1–2 grams,
  character word-boundary 2–5 grams, and a word+char union. Two text-construction
  modes: `claim [SEP] evidence` vs. `evidence`-only.
- **Classifiers.** Logistic Regression (`liblinear`, binary), Linear SVM
  (`LinearSVC`), and Complement Naive Bayes — all scikit-learn, all CPU,
  single-threaded, fixed `random_state=42`. Class imbalance handled via
  `class_weight="balanced"` (and natural-prior variants for comparison).
- **Model selection (train-only).** The feature/model/hyperparameter combination
  was chosen by **cross-validation on `train` only**, then the winner was **refit on
  the full binary train split and predicted validation once**. Validation was never
  used for fitting or tuning.
- **CV leakage fix (critical).** Plain `StratifiedKFold` over *pairs* was found to
  leak **claim identity** across folds: within `train`, each claim contributes ~1.9
  evidence pairs that share the same claim text **and** the same gold label (0 of 504
  train claim-texts have mixed labels). Ungrouped CV therefore memorizes
  claim→label and was wildly optimistic (CV ≈ 0.66) while its winner collapsed on
  validation (≈ 0.37, below the majority floor). The fix — **`StratifiedGroupKFold`
  grouped by claim text** (train-only, contract-compliant) — makes CV estimate
  generalization to *unseen* claims, matching what the held-out validation measures.
  This is documented as finding I20.
- **Selected primary config.** Logistic Regression, **evidence-only** text,
  **char\_wb (2,5)** TF-IDF, `C=0.5`, `class_weight="balanced"`. The full binary
  grid clustered tightly (CV macro-F1 ≈ 0.43–0.48), so the ceiling is a property of
  the representation, not of a single unlucky config.

### 3.3 Baselines

- **Majority-class floor** — predict the most frequent class (SUPPORT) for every
  pair; macro-F1 ≈ 0.39 on the binary subset.
- **Stratified priors-random floor** — sample predictions from the class priors;
  for a two-class stratified predictor macro-F1 ≈ 0.50 regardless of imbalance.
- **External context anchors (not thresholds for this baseline).** Wadden et al.
  (2020), Table 3, 3-way dev accuracy given gold rationales: claim-only 44.5,
  abstract-only 53.3, SciBERT 69.2, BioMedRoBERTa 71.7, RoBERTa-large 75.7. These
  are **GPU transformer** results and are reported here only as context for where a
  lightweight model sits — they are **not** a bar the lightweight baseline was
  expected to meet.

### 3.4 Evaluation Metrics

Accuracy, **macro-F1 (headline)**, and per-class precision/recall/F1. Macro-F1 is
the headline because accuracy is trivially gamed under heavy imbalance (an
always-NOINFO 3-way predictor scores ~0.89 accuracy but ~0.31 macro-F1).

### 3.5 Reproducibility

Deterministic single entrypoint `code/run_experiment.py`; seed = 42; single-threaded
(`OMP_NUM_THREADS=1`); Python 3.12.13, scikit-learn 1.9.0, numpy 2.5.1; wall-clock
≈ 271 s on CPU (provenance only — never scored). Reproduce with:

```bash
OMP_NUM_THREADS=1 python code/run_experiment.py
```

The runner self-validates: exact id-set equality against the gold binary subset
(338) and full validation set (3,078), legal-label restriction, self-report
integrity, and a repeat-run determinism check.

---

## 4. Results

### 4.1 Primary task — binary SUPPORT vs CONTRADICT (validation, n = 338)

Runner's own recompute (authoritative value comes from the sealed scorer):

| Metric | Value |
|---|---|
| Accuracy | 0.438 |
| **Macro-F1 (headline)** | **0.413** |
| Majority-class floor (macro-F1) | 0.390 |
| Stratified priors-random floor (macro-F1) | ≈ 0.50 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| SUPPORT | 0.568 | 0.505 | **0.534** | 216 |
| CONTRADICT | 0.267 | 0.320 | **0.291** | 122 |

**Reading.** Binary macro-F1 (0.413) is **above the majority floor (0.390)** but
**below the stratified priors-random floor (≈0.50)**, so it does **not** clear the
pre-registered beat-the-floor gate. The gain over "always SUPPORT" comes almost
entirely from the SUPPORT class; CONTRADICT F1 (0.291) is poor.

### 4.2 Binary confusion matrix (validation)

| gold ＼ pred | SUPPORT | CONTRADICT |
|---|---|---|
| **SUPPORT** (216) | 109 | 107 |
| **CONTRADICT** (122) | 83 | 39 |

The near-even split of SUPPORT into the two predicted classes, and the majority of
CONTRADICT pairs being predicted SUPPORT, show the classifier is close to *guessing*
the support/refute direction — consistent with a below-priors-random macro-F1.

### 4.3 Secondary diagnostic — 3-way (validation, n = 3,078)

| Metric | Value |
|---|---|
| Accuracy | 0.848 |
| Macro-F1 | 0.383 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| NOINFO | 0.948 | 0.936 | 0.942 | 2,740 |
| SUPPORT | 0.162 | 0.176 | 0.169 | 216 |
| CONTRADICT | 0.037 | 0.041 | 0.039 | 122 |

High accuracy is an artifact of the ~89% NOINFO prior: the model is good at
detecting *no relevant evidence* but very weak on the two minority relation classes,
mirroring the binary result.

### 4.4 Output files

- `results/predictions_binary_val.jsonl` — 338 lines, `{"id","pred"}`, ids == gold
  binary subset (primary, drives the gate).
- `results/predictions_threeway_val.jsonl` — 3,078 lines (secondary diagnostic).
- `results/metrics.json` — runner metrics + full CV selection grid (provenance /
  integrity cross-check only).
- `results/run_meta.json` — seed, versions, CPU-only confirmation, entrypoint.

---

## 5. Analysis & Discussion

### 5.1 Does the evidence support the hypothesis?

**Weakly.** The two clauses of the hypothesis split apart:

1. *"reproducible CPU-bounded baseline"* — **supported.** The pipeline is
   deterministic, single-threaded, runs in ~4.5 min on CPU, and regenerates
   byte-identical predictions.
2. *"classifying … as supporting or contradicting"* — **not supported above chance.**
   Binary macro-F1 clears the constant-majority floor but lands below the
   stratified priors-random floor, and the confusion matrix shows near-symmetric
   mixing. The model has not learned the support/contradict distinction.

### 5.2 Error taxonomy (representative misclassifications)

The failures are not random noise; they are exactly the cases where the *lexical
content is similar but the logical direction differs* — precisely what bag-of-words
cannot encode.

**CONTRADICT judged SUPPORT** (evidence shares topic vocabulary but reverses the
claim's polarity):

- Claim: *"ALDH1 expression is associated with better breast cancer outcomes."*
  Evidence: *"…expression of ALDH1 … correlated with **poor** prognosis."* The
  shared terms (ALDH1, breast, prognosis) dominate; the antonym *better* vs. *poor*
  is invisible to TF-IDF.
- Claim: *"A high microerythrocyte count raises vulnerability to severe anemia …"*
  Evidence: *"…increased erythrocyte count … may contribute to their **protection
  against** SMA."* Same entities, opposite effect.

**SUPPORT judged CONTRADICT** (correct support expressed with hedging or numeric
evidence lacking obvious positive lexical cues):

- Claim: *"Activation of PPM1D suppresses p53 function."* Evidence: *"…enhanced
  suppression of p53 … hyperactive PPM1D isoforms."* Genuine support, but the
  surface cues are weak/ambiguous for a linear model.
- Claim: *"1/2000 in UK have abnormal PrP positivity."* Evidence quotes a prevalence
  of "493 per million" — support that requires **numeric reasoning**, not lexical
  matching.

**Failure mode summary.** The dominant error is **directional/antonymic**: claim and
evidence overlap heavily in scientific vocabulary while differing in a single
polarity/negation/quantity cue that carries the SUPPORT-vs-CONTRADICT signal. TF-IDF
n-grams represent *presence* of terms, not their *relational role*, so the classifier
defaults to topical similarity — which is uninformative for this label.

### 5.3 Why the ceiling is real

The entire bounded grid (word/char/union × LogReg/LinearSVC/ComplementNB ×
balanced/natural × claim+evidence/evidence-only) clustered at CV macro-F1 ≈
0.43–0.48. Enriching the grid did not raise the ceiling. Combined with the error
taxonomy, this indicates a **representational** limit of non-contextual bag-of-
n-grams for directional entailment, not a tuning shortfall. This is consistent with
Wadden et al.'s own jump straight from weak claim-only/abstract-only ablations to
transformers for this kernel.

### 5.4 The CV-leakage lesson

The single most consequential implementation finding (I20) was that **claim-grouped
CV is mandatory**. Ungrouped pair-level CV overstated performance by ~0.2 macro-F1
because claims repeat across pairs with a constant label. Any future SciFact
label-prediction baseline should group by claim; otherwise model selection is
optimistic and generalization estimates are invalid.

---

## 6. Limitations

- **Below-floor primary result.** The gated metric does not clear the beat-the-floor
  bar. We report this as an honest, pre-registered negative outcome; we did **not**
  expand scope (no transformers, no GPU, no change of scored split / framing / gated
  metric, no fitting or tuning on validation) to force a pass.
- **Severe class imbalance.** NOINFO ~89% at the pair level makes 3-way accuracy
  misleading (hence macro-F1 headline); the binary minority class (CONTRADICT, 122
  val pairs) is small, so its per-class metrics are high-variance.
- **Small binary training set.** Only 957 SUPPORT/CONTRADICT training pairs limit the
  capacity a linear model can usefully exploit.
- **No held-out test split.** SciFact test labels are withheld, so **validation
  doubles as the scored split and the indirect model-selection target**. Although
  selection used train-only grouped CV (validation never fitted/tuned), validation is
  not a pristine, never-observed test set; results should be read with that caveat.
- **Representational limit.** TF-IDF cannot encode negation, antonymy, or numeric
  comparison — the very cues this task hinges on. This bounds what the *lightweight*
  family can achieve here, independent of tuning effort.
- **Reproducibility scope.** Determinism verified in this environment (fixed seed,
  single thread, pinned versions); different BLAS/scikit-learn builds could shift
  low-order digits without changing the qualitative conclusion.

---

## 7. Conclusions & Next Steps

**Answer to the research question.** A lightweight CPU-only TF-IDF + linear
classifier *is* a reproducible baseline and beats the trivial majority-class floor,
but it **does not** learn the SUPPORT-vs-CONTRADICT distinction above a priors-random
baseline. The hypothesis is therefore **only weakly supported**: reproducible and
non-trivial-vs-majority, yet not a demonstration of genuine claim/evidence relation
learning. This negative result is a legitimate, informative outcome of a pre-
registered beat-the-floor evaluation, not an implementation defect.

**Recommended follow-ups (out of scope for this lightweight run):**

1. **Polarity/negation-aware features** — inject antonym pairs, negation cues, and
   numeric-comparison features that TF-IDF misses; test whether they lift CONTRADICT
   F1 while staying CPU-only.
2. **Lightweight contextual embeddings** — frozen sentence-embedding features
   (e.g., a small pretrained encoder used only as a feature extractor) with a linear
   head, quantifying the CPU cost/accuracy trade-off vs. full transformer fine-tuning.
3. **Data augmentation / transfer** — leverage FEVER or NLI data (as Wadden et al.
   do) to compensate for the tiny 957-pair binary train set.
4. **Claim-grouped evaluation as standard practice** for any SciFact
   label-prediction baseline, per the leakage finding (I20).
5. **A held-out claim-disjoint internal test split** carved from train, so future
   comparisons do not use validation as both selection target and scored set.

---

### Reproduction pointers

| Artifact | Path |
|---|---|
| Entrypoint (deterministic) | `code/run_experiment.py` |
| Binary predictions (primary) | `results/predictions_binary_val.jsonl` |
| 3-way predictions (secondary) | `results/predictions_threeway_val.jsonl` |
| Runner metrics + CV grid | `results/metrics.json` |
| Run provenance | `results/run_meta.json` |
| Anchor paper | `papers/wadden2020_scifact_fact_or_fiction.pdf` |
| Paper draft | `papers/scifact_baseline.tex` |
| Living plan / progress | `plans/experiment_runner_plan.md` |
