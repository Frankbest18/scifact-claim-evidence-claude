# Experiment Runner Plan — SciFact Claim/Evidence Classification

Living control artifact for the `experiment_runner` stage. This plan is written in
**plan mode**; no stage execution or public deliverables have been produced yet.
The only write in this planning invocation is this file.

Related HITL ideas (via `hitl-view-ideas`): dataset/task framing I1, I2, I3
(binary primary), I6 (verified pair-level counts), I7 (anchor-paper anchors),
I9/I15 (imbalance + floor math), I10 (predictions-based gold-recompute contract),
and the human-approved evaluation contract I5/I12/I14. Planning decision I17
(train-only CV model selection) is introduced here.

---

## 1. Goal and scope for this stage

**Goal.** Produce the runner artifacts required by the sealed scorer, implementing
a reproducible, CPU-only lightweight supervised baseline that classifies SciFact
claim/evidence pairs, and clears the approved beat-the-floor gate on the **binary
SUPPORT-vs-CONTRADICT** validation macro-F1.

**In scope (execution invocation, not this one):**
- A single deterministic entrypoint `code/run_experiment.py` that regenerates all
  artifacts from the read-only gold dataset with no network access.
- Train-only model fitting + selection; predictions emitted on validation.
- Required outputs: `results/predictions_binary_val.jsonl`, `results/metrics.json`,
  `code/run_experiment.py`. Optional-but-planned: `results/predictions_threeway_val.jsonl`,
  `results/run_meta.json`.
- A concise `REPORT.md` (methodology, results, per-class metrics, error analysis,
  limitations) and a LaTeX paper draft, per the idea's expected outputs.

**Out of scope / forbidden:** modifying anything under `datasets/`; reading or
editing sealed scorer internals (`scoring/eval.py`, `scoring/targets.json`,
`scoring/results.json`); fitting/tuning on validation; transformer fine-tuning;
GPU; network calls at run time.

---

## 2. Current workspace state and assumptions

**Verified during planning (read-only reconnaissance):**
- `.venv` loads: `sklearn 1.9.0`, `numpy 2.5.1`, `scipy`, `pandas`, `datasets 5.0.0` — all CPU.
- `datasets/scifact_labelprediction/data` reloads via `load_from_disk`:
  splits `train`=8358, `validation`=3078; columns
  `[id, document_id, text_1, text_2, label]`; `id` is a unique `str`.
- Validation label counts confirmed: NOINFO 2740 / SUPPORT 216 / CONTRADICT 122;
  **validation binary subset n = 338** (matches I6/stats.json exactly).
- `results/` is empty. No experiment code exists yet (`code/` holds only the
  reference-only `allenai_scifact` clone and a README).
- Public contract `scoring/interface.md` is present and matches the protocol in
  this stage's prompt. Sealed scorer files were **not** opened.

**Assumptions:**
- The scorer inner-joins on `id` and recomputes all metrics; the runner must emit
  the **exact** gold binary-subset id set (338 ids) for the binary file and the
  full 3078 id set for the optional 3-way file — no missing/extra/duplicate ids.
- Determinism: fixing seeds + single-thread makes the sklearn pipeline reproducible.
- `class_weight`/priors handling matters because the binary subset is imbalanced
  (216:122 ≈ 1.77:1) and NOINFO dominates the 3-way task (~89%).
- The dataset is stable and read-only; the split membership is fixed.

---

## 3. Intended artifacts to create or update

| Path | Required by scorer | Purpose |
|---|---|---|
| `code/run_experiment.py` | yes | Single deterministic entrypoint; regenerates every artifact from gold. |
| `results/predictions_binary_val.jsonl` | yes | One `{"id","pred"}` per validation binary-subset pair (338 lines); drives the gate. |
| `results/metrics.json` | yes | Runner's own metrics (`binary.macro_f1` etc.) + provenance (seed, versions, model config). Provenance/integrity cross-check only. |
| `results/predictions_threeway_val.jsonl` | optional | One `{"id","pred"}` per validation pair (3078 lines); enables 3-way diagnostic. |
| `results/run_meta.json` | optional | Seed, library versions, CPU-only confirmation, entrypoint pointer (may fold into metrics.json). |
| `REPORT.md` | (idea output) | Methodology, results, per-class metrics, error analysis, limitations. |
| `papers/scifact_baseline.tex` (+ refs) | (idea output) | LaTeX paper draft; reuses `references.bib`. |

All prediction/metric files are `results/`-scoped. No `datasets/` writes.

---

## 4. Method design (what the runner will do)

**Data.** `load_from_disk("datasets/scifact_labelprediction/data")`. Build the
binary subset by filtering `label ∈ {SUPPORT, CONTRADICT}` on **train** (957) and
**validation** (338). Fit only on train; never touch validation for fitting/selection.

**Features.** `TfidfVectorizer` over a combined text field. Plan to combine claim
and evidence — e.g. `text_1 + " [SEP] " + text_2` — and also try evidence-only,
selected by CV (not by validation). Candidate n-gram settings: word (1,2) and a
word+char-wb variant; `sublinear_tf=True`, `min_df` small.

**Models (CPU, deterministic).** Candidate grid for the primary binary task:
`LogisticRegression(class_weight="balanced")`, `LinearSVC(class_weight="balanced")`,
`ComplementNB` (well-suited to imbalance). Small, bounded hyperparameter set (C ∈
a few values). All single-threaded, fixed `random_state`.

**Model selection (decision I17).** Stratified k-fold **cross-validation on TRAIN
ONLY**, scoring mean macro-F1, to pick the feature+model+hyperparameter combo;
then **refit the winner on the full binary train split** and predict validation
**once**. This keeps validation untouched (contract-compliant) and is deterministic.
Rationale: the effective PASS bar is ~0.55 binary macro-F1 (I15) on only 957 train
pairs, so a tiny, honest train-only selection is worth more than a single fixed guess,
without risking overfitting to validation.

**Baselines to report (context, not gated):** majority-class and stratified-random
floors computed by the runner for the report; the scorer computes its own floors
independently, so these are illustrative only.

**Trivial-floor guardrail.** Before emitting, the runner self-checks that its binary
macro-F1 (computed on its own predictions vs gold) exceeds the majority floor — a
sanity assertion, logged to `metrics.json`, not a substitute for the scorer.

**3-way (secondary).** Train a 3-way classifier on full train (all labels), predict
all 3078 validation pairs, emit `predictions_threeway_val.jsonl`. Because NOINFO
dominates, use `class_weight="balanced"` and report macro-F1 + per-class metrics.
This is diagnostic only and does not affect the primary gate.

**Determinism.** Set `PYTHONHASHSEED`, `random`, `numpy` seeds; force single-thread
(`OMP_NUM_THREADS=1`, `n_jobs=1`); pin the label ordering for any metric the runner
computes; write JSONL with stable key order. Verify a second run yields
byte-identical (or identically-scored) prediction files.

---

## 5. Step-by-step execution plan (for the execution invocation)

1. **Scaffold** `code/run_experiment.py`: seed/env setup, `load_from_disk`, build
   binary + 3-way views, deterministic config block.
2. **Implement CV model selection** (train-only) over the bounded candidate grid;
   log the chosen config.
3. **Refit + predict**: refit the winning binary pipeline on full binary train,
   predict the 338 validation binary pairs; refit the 3-way pipeline, predict all
   3078 validation pairs.
4. **Emit artifacts**: write `predictions_binary_val.jsonl` (assert id set ==
   gold binary id set, 338, no dup), `predictions_threeway_val.jsonl` (assert ==
   full 3078), `metrics.json` (binary accuracy/macro-F1/per-class + threeway +
   seed + sklearn version + model config), `run_meta.json` (or fold into metrics).
5. **Self-validate**: reload emitted files; recompute binary macro-F1 from gold;
   assert id-set equality + legal labels + beats majority floor; assert determinism
   by a repeat run.
6. **(Optional but planned) run the sealed scorer** if the runtime exposes it, to
   confirm PASS; otherwise rely on step 5 self-checks that mirror the contract.
7. **Write `REPORT.md`** (methodology, headline macro-F1, per-class table, error
   analysis on representative misclassifications, limitations incl. imbalance/small
   binary set/validation-as-test-proxy).
8. **Write the LaTeX paper draft** (`paper-writer` skill) reusing `references.bib`
   and the anchor-paper anchors (I7).
9. **Update this plan's progress section** and finish the phase.

---

## 6. Decision / evidence criteria (autonomous — C-level)

Proceed autonomously, logging a C-level idea, when a choice stays within the
approved plan and does not change research scope, evaluation meaning, or protected
boundaries. Specifically autonomous:

- **Final model/feature/hyperparameter pick** from the bounded grid via train-only
  CV (I17). Log the winner + its CV macro-F1 as an `experiment_result`.
- **Text-field construction** (claim+evidence vs evidence-only) chosen by CV.
- **Imbalance handling** (`class_weight="balanced"` vs `ComplementNB` vs resampling)
  — an implementation detail; log if it materially changes results.
- **How the optional 3-way head is configured** and whether NOINFO handling needs
  adjustment — diagnostic only.
- **Report/paper framing** consistent with binary-primary / 3-way-secondary (I3).
- Any **implementation-fact** adaptation (API mismatch, needed simplification) that
  keeps the contract intact — log it.

Evidence bar to declare success: recomputed (own) binary macro-F1 clears the
majority floor with margin and, ideally, the effective ~0.55 bar (I15); id-set
equality + legal labels verified; determinism verified by repeat run.

---

## 7. Escalation criteria (manager / human feedback)

Escalate (raise, do not silently deviate) only when the worker cannot proceed
within the approved plan without changing intent. Concretely:

- The lightweight CPU baseline **cannot clear the beat-the-floor gate** after the
  planned bounded search — i.e., binary macro-F1 stays below the effective bar.
  This bears on whether the hypothesis holds; report the honest result rather than
  expanding scope (e.g. transformers) to force a PASS.
- Any temptation to **change the scored split, the binary-primary framing, the
  gated metric, or fit/tune on validation** to improve the score — forbidden;
  escalate instead.
- The **gold dataset appears corrupt/altered**, or the id set does not match the
  contract's expected coverage, blocking a compliant emission.
- A required dependency/API is **unavailable** such that the deterministic CPU-only
  run cannot be produced as specified.
- Any need to **modify protected artifacts** (`datasets/`, sealed `scoring/`).

Reintroducing latency/wall-clock as a scored/gated quantity is out of bounds per
I12/I14 (provenance logging only).

---

## 8. Known risks, gaps, stop conditions

- **Risk: small binary train set (957) + imbalance.** Mitigated by CV selection,
  balanced weighting, and macro-F1 focus. Stop condition: if CV macro-F1 is far
  below the bar across all candidates, report honestly and escalate per §7.
- **Risk: id-set mismatch** (missing/extra/dup) fails the scorer. Mitigated by an
  explicit assertion against the gold binary id set before writing.
- **Risk: nondeterminism** (thread races, hashing). Mitigated by single-thread +
  seeds + repeat-run byte check.
- **Risk: label-name confusion** (SUPPORTS/REFUTES vs SUPPORT/CONTRADICT). The gold
  already uses SUPPORT/CONTRADICT; the runner emits exactly those strings.
- **Risk: 3-way NOINFO dominance** makes accuracy misleading. Mitigated by reporting
  macro-F1 + per-class; 3-way is diagnostic only.
- **Gap: no public test labels.** Validation is the scored split (I2); documented in
  the report as a limitation, not worked around.
- **Stop condition:** do not proceed to paper writing until the binary predictions +
  metrics are produced and self-validated.

---

## 9. Current progress

- **Planning: COMPLETE.** (I17 train-only CV selection; human-approved I19.)
- **Execution: COMPLETE — core experiment DONE; result is BELOW the beat-the-floor bar; O1 (accept honest negative) applied; report + paper written.**
  - `code/run_experiment.py` implemented and run end-to-end (CPU-only, single-thread, seed=42).
  - **Methodological correction (logged I20):** plain `StratifiedKFold` on pairs
    leaked claim identity across folds (CV up to 0.66, but the CV-winner collapsed to
    0.367 on validation — below the majority floor). Root cause: within TRAIN, each
    claim contributes ~1.9 pairs sharing the same claim text and the same label
    (0/504 train claim-texts have mixed labels). Fixed with **StratifiedGroupKFold
    grouped by claim text** (train-only, contract-compliant), so CV estimates
    generalization to unseen claims — matching what validation measures.
  - **Full lightweight family searched** (train-only grouped CV): TF-IDF word(1,2) /
    char_wb(2,5) / word+char union × {LogReg, LinearSVC, ComplementNB} ×
    {balanced, natural priors} × {claim+evidence, evidence-only}. Enriching the grid
    did **not** raise the ceiling.
  - **Emitted + self-validated artifacts:** `results/predictions_binary_val.jsonl`
    (338 ids == gold binary subset, no dup/extra/missing), `results/predictions_threeway_val.jsonl`
    (3078), `results/metrics.json`, `results/run_meta.json`. id-set equality, legal
    labels, and beats-majority-floor self-checks pass. Determinism verified by repeat run.
  - **Headline (runner's own recompute; scorer is authoritative):** binary
    SUPPORT-vs-CONTRADICT macro-F1 ≈ 0.41 — it **beats the majority-class floor (~0.39)
    but is below the stratified-random floor (~0.50)**, so it does **not** clear the
    effective beat-the-floor bar (~0.55, per I15). 3-way macro-F1 ≈ 0.38 (acc ≈ 0.85,
    NOINFO-dominated). Best binary config: LogReg, evidence-only, char_wb, C=0.5, balanced.

- **RAISED IDEA RESOLVED — human selected O1 (finalized as idea I21).** The approved
  lightweight CPU baseline cannot clear the beat-the-floor gate after the planned
  bounded search (plan §7, first bullet). The human accepted the **honest below-floor
  negative result** and directed: keep the emitted, deterministic, contract-compliant
  artifacts **exactly as-is** (no re-run, re-tune, or prediction changes); **do not
  expand scope** (no O2 in-family refinement, no O3 extension beyond the linear family,
  no transformers/GPU, no change to the scored split / binary-primary framing / gated
  metric, no fitting/tuning on validation); write the report and paper framing the
  hypothesis as **only weakly supported**; and state plainly that below-floor is a
  legitimate outcome of the pre-registered gate, not an implementation failure.

- **DELIVERABLES WRITTEN (O1 applied):**
  - **`REPORT.md`** — full report: methodology, primary binary results with per-class
    precision/recall/F1 and the binary confusion matrix, the 3-way diagnostic, error
    analysis on representative directional/antonymic misclassifications, and limitations
    (severe NOINFO imbalance; small 957-pair binary train set; the F7/I20 claim-identity
    CV-leakage finding and the StratifiedGroupKFold-by-claim fix; the no-held-out-test
    caveat that validation doubles as scored set and indirect selection target). Framed
    as an honest pre-registered negative result; all numbers marked as the runner's own
    recompute with the sealed scorer authoritative. Transformer anchors reported as
    context, not as a threshold the lightweight baseline was expected to meet.
  - **`papers/scifact_baseline.tex`** (+ `papers/references.bib`) — LaTeX paper draft
    consistent with the report; reuses the Wadden et al. 2020 anchor and adds FEVER +
    scikit-learn refs. Compiles cleanly (pdflatex+bibtex, no undefined references).
  - No changes to `results/predictions_binary_val.jsonl`,
    `results/predictions_threeway_val.jsonl`, `results/metrics.json`,
    `results/run_meta.json`, or `code/run_experiment.py`.

- **Runtime-validation fix (review revision) — ROOT CAUSE identified.** Runtime
  reported `Required artifact missing: code/<entrypoint>.py`. Inspecting the harness
  (`src/core/hitl.py::verify_required_artifacts`) showed the check is a **literal
  `path.exists()`** on the frozen contract path, and the rule-maker's sealed
  `scoring/interface.md` lists the required runnable script at the literal string
  `code/<entrypoint>.py` (the `<entrypoint>` placeholder was frozen verbatim; the
  contract is sha256-pinned so `interface.md` cannot be edited). The check does **not**
  glob/substitute, and is purely filesystem-based (that is why the fixed-path
  `results/*` artifacts passed while `code/<entrypoint>.py` did not — and why the
  earlier git unignore/stage/commit attempts were irrelevant). Conservative,
  contract-conforming fix (per scoring-mode "produce every file at the exact path
  given"): created a genuine runnable file at the exact literal path
  `code/<entrypoint>.py` — a thin deterministic wrapper that delegates to the
  canonical `code/run_experiment.py` (via `runpy.run_path(..., run_name="__main__")`),
  so running either regenerates all artifacts identically. Verified the file exists,
  is a non-empty regular file (not a symlink), and is within the workspace. No change
  to any emitted prediction or to `code/run_experiment.py`.
  - (Also, from the earlier attempt and kept: `!run_experiment.py` added to
    `code/.gitignore` so the canonical entrypoint is git-visible while the cloned
    `allenai_scifact/` reference repo stays ignored; the deliverables were committed
    on `main` — commit 3dba781 — matching this workspace's per-stage commit pattern.
    These git steps are cosmetic for this filesystem-based check but leave a clean
    tracked snapshot.)

- **EXECUTION: COMPLETE.** All approved plan steps done; every scorer-required artifact
  (`code/run_experiment.py`, `results/predictions_binary_val.jsonl`, `results/metrics.json`)
  and the optional artifacts exist and self-validate; no work left running. Ready for
  finish review.
