# Literature Review — SciFact Claim/Evidence Classification

## Research Area Overview

**Scientific claim verification** is the task of deciding whether evidence from
the research literature *supports*, *refutes*, or is *neutral toward* a given
scientific claim. It is a specialization of the broader fact-checking / natural
language inference (NLI) family (FEVER, UKP Snopes) to the biomedical/scientific
domain, where verification demands domain knowledge and reasoning over
quantities and statistical language. The **SciFact** dataset (Wadden et al.,
EMNLP 2020) is the canonical benchmark and the anchor for this project.

Our hypothesis narrows the problem to its core supervised-classification kernel:
given a **claim + evidence-sentence pair**, predict the relation label — and asks
whether a **lightweight, CPU-bounded** classifier (TF-IDF + linear model) is a
reproducible baseline for it. This corresponds precisely to the
`LABELPREDICTION` stage of the SciFact pipeline, isolated from the retrieval and
rationale-selection stages.

## Key Papers

### Paper 1: Fact or Fiction: Verifying Scientific Claims
- **Authors**: Wadden, Lin, Lo, Wang, van Zuylen, Cohan, Hajishirzi
- **Year / Venue**: 2020, EMNLP (pp. 7534–7550)
- **Source**: https://aclanthology.org/2020.emnlp-main.609/ · code/data:
  https://github.com/allenai/scifact
- **Key contribution**: Introduces the scientific claim verification task and the
  SciFact dataset — 1,409 expert-written atomic claims verified against a 5,183-
  abstract corpus, annotated with SUPPORTS/REFUTES/NOINFO labels **and**
  sentence-level rationales.
- **Methodology**: VERISCI, a 3-stage pipeline —
  1. **AbstractRetrieval** — top-k abstracts by **TF-IDF** similarity to the claim.
  2. **RationaleSelection** — a BERT-style sentence classifier picks rationale
     sentences.
  3. **LabelPrediction** — a BERT-style model concatenates `[rationale, SEP,
     claim]` and predicts a 3-way label {SUPPORTS, REFUTES, NOINFO}.
- **Datasets used**: SciFact (own); FEVER and UKP Snopes for
  domain-adaptation/pretraining experiments.
- **Baselines / ablations (LabelPrediction, 3-way accuracy on the DEV set, given
  gold rationales — Table 3)**:
  | Setting | Accuracy |
  |---|---|
  | Claim-only (no evidence) | 44.5 |
  | Abstract-only | 53.3 |
  | SciBERT | 69.2 |
  | BioMedRoBERTa | 71.7 |
  | RoBERTa-large (trained on SciFact) | **75.7** |
  | FEVER + SciFact (transfer) | 81.9 |
- **Evaluation metrics**: Full task uses FEVER-style micro-F1 at abstract and
  sentence granularity (label-only and label+rationale). The isolated
  LabelPrediction module is reported as **3-way accuracy**.
- **Code available**: Yes (heavy: torch/transformers, GPU-oriented).
- **Relevance**: Anchor paper. Its **claim-only 44.5%** and **abstract-only
  53.3%** ablations are the most directly comparable reference points for a
  lightweight, non-transformer classifier: our TF-IDF + linear model uses the
  same (claim, evidence-sentence) inputs as the LabelPrediction module but with
  classical ML instead of a fine-tuned BERT. The paper's own use of **TF-IDF**
  for retrieval validates TF-IDF as an accepted lightweight representation in
  this benchmark.

### Related work referenced by the anchor (context, not downloaded)
- **FEVER** (Thorne et al., 2018) — the large synthetic Wikipedia fact-checking
  benchmark; source of the FEVER-score evaluation style and of transfer data.
- **UKP Snopes** (Hanselowski et al., 2019) — natural political fact-checking
  claims; a transfer source in the anchor's ablations.
- **ERASER / BERT-to-BERT** (DeYoung et al., 2020a) — the pipeline design VERISCI
  follows.
- **MultiVerS** (Wadden et al., 2022, dwadden/multivers) — later SOTA on SciFact;
  noted for completeness but out of scope (heavyweight, not a lightweight
  baseline).

## Common Methodologies
- **Pipeline decomposition** (retrieve → select rationale → label) is standard
  for scientific claim verification.
- **TF-IDF** for the retrieval/selection stage; **fine-tuned transformers**
  (SciBERT, BioMedRoBERTa, RoBERTa) for rationale selection and label prediction.
- **Domain adaptation / transfer** (FEVER, UKP Snopes → SciFact) measurably helps
  the small-data SciFact task.

## Standard Baselines (for the label-prediction kernel)
- **Claim-only** (label from the claim alone): 44.5% acc — a "no-evidence"
  lower bound that our model should clearly beat.
- **Abstract-only**: 53.3% acc.
- **Fine-tuned transformer** (upper reference): 69–76% acc.
- For our lightweight family, the natural classical baselines are **TF-IDF +
  Logistic Regression / Linear SVM**, with **Naive Bayes** and a **majority-class
  / stratified** trivial baseline as sanity floors.

## Evaluation Metrics
- The anchor reports **3-way accuracy** for the isolated LabelPrediction module.
- Because SciFact labels are heavily imbalanced (NOINFO ≈ 88% at the pair level),
  **accuracy alone is misleading**. We add **macro-F1** (headline) plus per-class
  precision/recall/F1. Macro-F1 is standard for imbalanced multi-class text
  classification and prevents a trivial "always-NOINFO" predictor from looking
  strong.

## Datasets in the Literature
- **SciFact** — the primary benchmark (this project). Used here via the
  Hugging Face `bigbio/scifact` port, config `scifact_labelprediction_bigbio_pairs`.
- **FEVER**, **UKP Snopes** — transfer/pretraining sources in the anchor;
  optional, out of scope for the budget=0 baseline.

## Gaps and Opportunities
- **No lightweight, CPU-only baseline is reported** for SciFact label prediction:
  the anchor jumps from claim-only/abstract-only ablations straight to fine-tuned
  transformers. A reproducible TF-IDF + linear baseline fills that gap and gives
  downstream work a cheap, deterministic reference point — exactly the
  hypothesis.
- **Extreme class imbalance** at the pair level is under-emphasized in
  accuracy-only reporting; macro-F1 + per-class reporting is the mitigation.
- **Small labeled data** (957 SUP/CON training pairs for the binary task) limits
  model capacity — consistent with a lightweight-baseline framing, not a blocker.

## Recommendations for Our Experiment
- **Dataset**: `bigbio/scifact` → `scifact_labelprediction_bigbio_pairs`; score
  on the **validation** split (test labels withheld → no test split in this
  config).
- **Primary task**: binary **SUPPORT vs CONTRADICT** on evidence-bearing pairs
  (matches the hypothesis wording "supporting or contradicting"); **secondary**:
  full 3-way incl. NOINFO for comparability with the SciFact literature.
- **Methods**: TF-IDF (word + char n-grams) → Logistic Regression and Linear SVM
  (primary); Multinomial/Complement Naive Bayes (secondary); majority-class /
  stratified trivial baselines as floors. All scikit-learn, single-CPU,
  deterministic with a fixed seed.
- **Metrics**: macro-F1 (headline) + per-class P/R/F1 + accuracy. Report the
  claim-only (44.5) and abstract-only (53.3) anchors from Table 3 as external
  reference points for the 3-way setting.
- **Methodological notes**: watch the label-name mapping (bigbio `CONTRADICT` =
  paper `REFUTES`); keep NOINFO in the secondary 3-way task; use the original
  AI2 S3 data release only as a fallback if the bigbio counts/labels look off.
