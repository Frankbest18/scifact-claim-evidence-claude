# Cloned Repositories

Repositories are **not** committed to git (see `.gitignore`); re-clone with the
commands below.

## Repo 1: allenai/scifact (VERISCI reference pipeline) — REFERENCE ONLY

- **URL**: https://github.com/allenai/scifact
- **Clone**: `git clone --depth 1 https://github.com/allenai/scifact.git code/allenai_scifact`
- **Location**: `code/allenai_scifact/`
- **Purpose**: Official code + data release for the anchor paper (Wadden et al.
  2020). It is the reference implementation of the SciFact task and the source of
  the official evaluation logic.
- **Key files**:
  - `verisci/evaluate/label_prediction.py` and
    `verisci/evaluate/label_accuracy_gold_inputs.py` — the official label-
    prediction evaluation (3-way, given gold rationales). Useful as the
    authoritative reference for what "label prediction accuracy" means.
  - `verisci/evaluate/lib/metrics.py` — metric definitions.
  - `verisci/inference/rationale_selection/tfidf.py` and
    `verisci/inference/abstract_retrieval/*` (`tfidf.py`, `oracle.py`) — confirm
    TF-IDF is used for the retrieval/selection stages (supports our choice of
    TF-IDF features for the lightweight classifier).
  - `verisci/training/label_prediction/transformer_scifact.py` — the BERT-based
    label predictor we are deliberately NOT reproducing.
  - `doc/evaluation.md`, `doc/data.md`, `doc/model.md` — task, data-format, and
    evaluation documentation.

- **Why it is REFERENCE ONLY (not the baseline we run)**: `requirements.txt`
  pins `torch==1.5.0`, `transformers==2.7.0`, `scispacy`, and downloads
  pre-trained BERT/RoBERTa checkpoints — a GPU-oriented, heavyweight pipeline.
  This directly conflicts with the research constraint **budget=0, CPU-only,
  reproducible lightweight classifier**. We therefore implement an independent
  scikit-learn TF-IDF + linear-model baseline (see `../resources.md`) and use
  this repo only to (a) confirm the task/label semantics and (b) cross-check the
  meaning of the reported metrics/accuracy anchors.

- **Notes**: The original data (`data.tar.gz` from the AI2 S3 bucket) is an
  alternative to the Hugging Face `bigbio/scifact` port if the bigbio labels/
  counts ever look off — this is the plan's documented fallback. We use the
  bigbio port as primary because it exposes the claim/evidence **pairs** framing
  directly (`scifact_labelprediction_bigbio_pairs`).
