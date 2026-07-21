# Datasets

Data files are **not** committed to git (see `.gitignore`); only documentation and
small JSON samples are tracked. The primary dataset is small (~3.4 MB on disk)
and can be re-materialized with the snippet below.

## Dataset 1: SciFact — Label Prediction (claim/evidence pairs)

### Overview
- **Source**: Hugging Face `bigbio/scifact`, config `scifact_labelprediction_bigbio_pairs`
- **Origin paper**: Wadden et al. 2020, "Fact or Fiction: Verifying Scientific
  Claims", EMNLP (`papers/wadden2020_scifact_fact_or_fiction.pdf`).
- **Task**: 3-way claim/evidence-pair classification.
- **Schema** (one row = one claim/evidence-sentence pair):
  - `id` (str), `document_id` (str)
  - `text_1` (str) — the **claim**
  - `text_2` (str) — the **evidence sentence** (rationale candidate)
  - `label` (str) — one of `SUPPORT`, `CONTRADICT`, `NOINFO`
    - (In the original paper these are `SUPPORTS` / `REFUTES` / `NOINFO`;
      the bigbio port renames `REFUTES`→`CONTRADICT`, `SUPPORTS`→`SUPPORT`.)
- **Splits (verified locally, pair-level)**:
  | Split | n | SUPPORT | CONTRADICT | NOINFO | binary subset (SUP+CON) |
  |-------|----|---------|-----------|--------|--------------------------|
  | train | 8358 | 616 | 341 | 7401 | 957 |
  | validation | 3078 | 216 | 122 | 2740 | 338 |
  - **There is NO test split in this config** — SciFact's official test labels
    are withheld (leaderboard-only). Evaluation therefore scores the
    **validation** split. If a locally held-out test is later required, carve
    it from `train`; never assume public test labels.
  - Text length (train): claims mean ~12.5 words (max 39); evidence mean ~24.1
    words (max 148).
- **License**: `cc-by-nc-2.0` (Creative Commons Attribution-NonCommercial).
  Research use OK; **no commercial use**.

### Class imbalance (important)
`NOINFO` dominates (~88.5% train, ~89% val). Any 3-way evaluation must report
**macro-F1** and per-class precision/recall/F1 in addition to accuracy;
accuracy alone is misleading here.

### Download / re-materialize
The data is cached under `~/.cache/huggingface/datasets/bigbio___scifact/` and
was saved to `datasets/scifact_labelprediction/data/` via `save_to_disk`.

Fastest path (already on this machine):
```python
from datasets import load_from_disk
ds = load_from_disk("datasets/scifact_labelprediction/data")
```

From scratch (requires Hugging Face Hub access):
```python
from datasets import load_dataset
ds = load_dataset("bigbio/scifact", "scifact_labelprediction_bigbio_pairs")
ds.save_to_disk("datasets/scifact_labelprediction/data")
```

### Building the primary binary task (SUPPORT vs CONTRADICT)
```python
from datasets import load_from_disk
ds = load_from_disk("datasets/scifact_labelprediction/data")
def binary(split):
    return split.filter(lambda r: r["label"] in ("SUPPORT", "CONTRADICT"))
train_bin, val_bin = binary(ds["train"]), binary(ds["validation"])   # 957 / 338 rows
```

### Sample data
See `scifact_labelprediction/samples/samples.json` (5 examples per class) and
`scifact_labelprediction/samples/stats.json` (verified counts / distributions).

Example rows:
```json
{"text_1": "32% of liver transplantation programs required patients to discontinue methadone treatment in 2001.",
 "text_2": "Policies requiring discontinuation of methadone in 32% of all programs contradict the evidence base for efficacy of long-term replacement therapies ...",
 "label": "SUPPORT"}
{"text_1": "1 in 5 million in UK have abnormal PrP positivity.",
 "text_2": "RESULTS Of the 32,441 appendix samples 16 were positive for abnormal PrP, indicating an overall prevalence of 493 per million population ...",
 "label": "CONTRADICT"}
```

## Companion configs (cached, for reference — not the primary resource)
- `scifact_claims_source` — claim-level records; confirms the original
  **claim-level** splits train 809 / val 300 / test 300 (fields: `id`, `claim`,
  `evidences`, `cited_doc_ids`). Useful if a claim-level (rather than pair-level)
  split is ever needed.
- `scifact_rationale_bigbio_pairs` — parallel ~11.4k pairs framed for rationale
  (evidence-sentence) selection rather than label prediction.
- `scifact_corpus_source` — the ~5.18k abstracts corpus (NOT cached locally;
  needs Hub access). Only required for the full retrieval pipeline, which is out
  of scope for the lightweight pair-classification baseline.
