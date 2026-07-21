# Artifact Protocol

The experiment_runner must produce the artifacts below. Conform exactly to
paths, signatures, and schemas. Any deviation will cause the post-run scorer
to fail (a hard, non-passing error).

The task is **SciFact claim/evidence label prediction**. The scored split is the
dataset's **validation** split (the SciFact test labels are withheld upstream, so
validation is the held-out evaluation split). The runner must **fit models on the
`train` split only** and emit predictions on `validation`. Do not train, tune, or
fit on validation data.

Gold source (read-only; do not modify): the materialized dataset at
`datasets/scifact_labelprediction/data`, reloadable with
`datasets.load_from_disk(...)`. Schema per row: `id` (str, unique join key),
`document_id` (str), `text_1` (claim), `text_2` (evidence sentence),
`label` ∈ {`SUPPORT`, `CONTRADICT`, `NOINFO`}.

The scorer recomputes all metrics itself from the gold labels and your emitted
**predictions**. Do not self-report the metric that decides the outcome — emit
predictions and let the scorer compute. A `metrics.json` you also emit is used
only for provenance and an integrity cross-check, never as the trusted score.

## Files to produce

| Path | Purpose | Required |
|---|---|---|
| `results/predictions_binary_val.jsonl` | Per-pair predictions for the binary SUPPORT-vs-CONTRADICT task over the validation binary subset (the evidence-bearing pairs whose gold label is SUPPORT or CONTRADICT) | yes |
| `results/metrics.json` | Runner's own computed metrics + run provenance (seed, library versions, model config); used for provenance and an integrity cross-check only | yes |
| `results/predictions_threeway_val.jsonl` | Per-pair predictions for the full 3-way task over ALL validation pairs; enables the secondary 3-way diagnostic | no |
| `results/run_meta.json` | Provenance: seed, library versions, CPU-only confirmation, and a pointer to the runnable entrypoint that deterministically regenerates all artifacts from the gold dataset (may instead be folded into `metrics.json`) | no |
| `code/<entrypoint>.py` | The runnable script that produces all of the above deterministically from `datasets/scifact_labelprediction/data` | yes |

Each `Path` cell contains exactly one backtick-delimited workspace-relative path.

## Entry points

### `results/predictions_binary_val.jsonl`

JSON Lines. **Exactly one object per validation binary-subset pair** — the
validation rows whose gold `label` is `SUPPORT` or `CONTRADICT`. Each line:

```json
{"id": "<gold id>", "pred": "<SUPPORT|CONTRADICT>"}
```

- `id`: must be a gold `id` from the validation binary subset. The set of `id`s
  you emit must **equal the gold binary-subset id set exactly** — no missing, no
  extra, no duplicate ids.
- `pred`: exactly one of `SUPPORT` or `CONTRADICT` (uppercase, no other values).
- One prediction per line; the file must be non-empty and fully parseable.

### `results/predictions_threeway_val.jsonl` (optional)

Same JSON-Lines shape over **all** validation pairs:

```json
{"id": "<gold id>", "pred": "<SUPPORT|CONTRADICT|NOINFO>"}
```

- `id` set must equal the full validation id set exactly (no missing/extra/dup).
- `pred` ∈ {`SUPPORT`, `CONTRADICT`, `NOINFO`}.
- If this file is absent, the 3-way diagnostic is reported as "not produced" and
  does not affect the primary outcome.

### `results/metrics.json`

A single JSON object. Recommended shape (the scorer reads `binary.macro_f1` for
its integrity cross-check; other fields are provenance):

```json
{
  "binary": {
    "accuracy": <float>,
    "macro_f1": <float>,
    "per_class": {
      "SUPPORT":    {"precision": <float>, "recall": <float>, "f1": <float>},
      "CONTRADICT": {"precision": <float>, "recall": <float>, "f1": <float>}
    }
  },
  "threeway": { "accuracy": <float>, "macro_f1": <float> },
  "seed": <int>,
  "sklearn_version": "<str>",
  "model": { "vectorizer": "<str>", "classifier": "<str>" }
}
```

- `binary.macro_f1`, if present, must be the runner's own macro-F1 computed on the
  same binary predictions it emitted. The scorer recomputes macro-F1 from the
  predictions and gold and compares; a **materially inflated** self-report (well
  beyond rounding) is treated as a contract violation. If `binary.macro_f1` is
  absent, the cross-check is skipped (no penalty) and the recomputed value stands.
- You may record wall-clock / train time here for provenance; it is **not** read,
  reported, or gated by the scorer.

## Invocation

The scorer loads the gold validation split from
`datasets/scifact_labelprediction/data` with `datasets.load_from_disk`, reads your
prediction JSONL file(s), inner-joins on `id`, asserts exact id-set coverage and
legal labels, then recomputes accuracy, macro-F1, and per-class precision/recall/F1
with scikit-learn under a fixed label ordering. The evaluation is deterministic:
the same predictions always yield the same outcome.

## Invariants

- Deterministic run: fix all random seeds; single-threaded is recommended. The
  entrypoint must regenerate every artifact byte-for-identically-scored from the
  gold dataset without network access.
- Do not modify anything under `datasets/`. Predictions go under `results/`.
- CPU-only execution within the run's time budget is an **implementation
  constraint** on the runner; it is not measured or gated by the scorer.

## What is measured (context only — do not tune)

- **binary_macro_f1_above_floor** (direction: max) — how far the recomputed binary
  SUPPORT-vs-CONTRADICT macro-F1 exceeds trivial baselines that the scorer computes
  itself from the same gold. Higher is better.
- Secondary diagnostics (reported, not gated): binary accuracy and per-class
  precision/recall/F1; and, if the 3-way predictions file is produced, 3-way
  accuracy / macro-F1 / per-class metrics.

The trivial baselines, numeric targets, seeds, and scorer internals are sealed.
Do not read `scoring/eval.py`, `scoring/targets.json`, or `scoring/results.json`.
