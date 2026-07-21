# Resources Catalog — SciFact Claim/Evidence Classification

## Summary
Resources gathered for the hypothesis: *lightweight supervised text classifiers
can provide a reproducible, CPU-bounded baseline for classifying SciFact
claim/evidence pairs as supporting or contradicting a scientific claim.*
Everything here is CPU-only, free/open, and reproducible (budget = 0).

## Papers
Total downloaded: 1

| Title | Authors | Year | File | Key Info |
|-------|---------|------|------|----------|
| Fact or Fiction: Verifying Scientific Claims | Wadden et al. | 2020 (EMNLP) | `papers/wadden2020_scifact_fact_or_fiction.pdf` | Anchor paper; defines the task + SciFact dataset; label-prediction dev-accuracy anchors (claim-only 44.5, abstract-only 53.3, RoBERTa-large 75.7). |

See `papers/README.md`. Chunked page PDFs in `papers/pages/`.

## Datasets
Total: 1 primary (+ 3 companion configs, cached, reference-only)

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| SciFact label-prediction pairs | HF `bigbio/scifact` / `scifact_labelprediction_bigbio_pairs` | train 8358 / val 3078 pairs (~3.4 MB) | 3-way claim/evidence pair classification | `datasets/scifact_labelprediction/data/` | No test split (labels withheld); ~88% NOINFO; license cc-by-nc-2.0. |

See `datasets/README.md` for schema, splits, download/re-materialize steps, and
`datasets/scifact_labelprediction/samples/{samples,stats}.json` for verified
samples and counts.

**Verified schema**: `text_1`=claim, `text_2`=evidence sentence, `label` ∈
{SUPPORT, CONTRADICT, NOINFO}. Label-name mapping vs the paper: `SUPPORT`=
SUPPORTS, `CONTRADICT`=REFUTES.

**Verified label distribution (pair level)**:
| Split | n | SUPPORT | CONTRADICT | NOINFO | binary subset |
|-------|----|---------|-----------|--------|----------------|
| train | 8358 | 616 | 341 | 7401 | 957 |
| validation | 3078 | 216 | 122 | 2740 | 338 |

## Code Repositories
Total: 1 (reference only)

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| allenai/scifact (VERISCI) | github.com/allenai/scifact | Official task code + evaluation reference | `code/allenai_scifact/` | Heavy torch/transformers pipeline; NOT run. Used to confirm task semantics + metric meaning. |

See `code/README.md`. Key reference files:
`verisci/evaluate/label_prediction.py`,
`verisci/evaluate/label_accuracy_gold_inputs.py`,
`verisci/inference/rationale_selection/tfidf.py`.

## Resource Gathering Notes

### Search strategy
User-specified resources (anchor paper + `bigbio/scifact`) were the highest
priority and were verified first; the anchor paper's own references
(FEVER, UKP Snopes, ERASER, MultiVerS) supplied the surrounding context. No
additional dataset search was needed — SciFact is the canonical benchmark and
directly matches the hypothesis.

### Selection criteria
- **Dataset**: `scifact_labelprediction_bigbio_pairs` chosen because it exposes
  the claim/evidence **pair** framing directly, matching "claim/evidence pair
  classification". Validation split is the scored split (test labels withheld).
- **Methods**: TF-IDF + linear models — strictly CPU-bounded, deterministic,
  standard lightweight baselines; satisfy budget=0.
- **Code**: the official repo is kept for reference only; its BERT/GPU pipeline
  conflicts with the CPU-only constraint, so we implement an independent
  scikit-learn baseline.

### Challenges encountered
- **HF Hub is offline in this environment**, but the three needed `bigbio/scifact`
  configs were already cached, so loading + `save_to_disk` succeeded. The
  corpus_source config (~5.18k abstracts) is not cached and not needed for the
  pair-classification baseline.
- Discrepancy vs planning estimates: the "809/300/300" figures are **claim-level**
  (confirmed via `scifact_claims_source`); the **pair-level** primary config has
  train 8358 / val 3078 and no test split. Documented and reconciled.

### Gaps and workarounds
- No public test labels → validation is the reproducible scored split; carve a
  held-out set from train if a test is later needed.
- Fallback: if bigbio labels/counts ever look off, use the original AI2 S3 data
  release (`data.tar.gz`, linked in the repo README).

## Recommendations for Experiment Design
1. **Primary dataset**: `datasets/scifact_labelprediction/data` (validation =
   scored split).
2. **Task framing**: binary SUPPORT-vs-CONTRADICT primary (957 train / 338 val
   pairs); full 3-way incl. NOINFO secondary.
3. **Baseline methods**: TF-IDF (word+char n-grams) → Logistic Regression &
   Linear SVM (primary); Multinomial/Complement Naive Bayes (secondary);
   majority-class / stratified trivial floors. Fixed seed, single CPU.
4. **Metrics**: macro-F1 headline + per-class P/R/F1 + accuracy. External
   reference anchors (3-way dev accuracy): claim-only 44.5, abstract-only 53.3,
   RoBERTa-large 75.7.
5. **Code to reuse**: scikit-learn (`TfidfVectorizer`, `LogisticRegression`,
   `LinearSVC`, `MultinomialNB`, `classification_report`, `f1_score`). Consult
   `code/allenai_scifact/verisci/evaluate/` for the authoritative metric
   definitions.

## Environment
- Isolated `uv` venv (`.venv`), Python 3.12; `pyproject.toml` with
  `[tool.uv] package = false`.
- Installed: `datasets`, `scikit-learn` (1.9.0), `pandas`, `numpy`, `scipy`,
  `pypdf`, `requests`. All pure-CPU.
