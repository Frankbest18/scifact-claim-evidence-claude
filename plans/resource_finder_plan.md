# Resource Finder Plan — SciFact Claim/Evidence Classification

_Living control artifact for the `resource_finder` stage. Status: planning complete, awaiting manager review._

## 1. Goal and scope for this stage

Assemble and validate the concrete resources — dataset(s), the anchor paper,
baseline/method references, and tooling — needed to test the research
hypothesis:

> Lightweight supervised text classifiers can provide a reproducible,
> CPU-bounded baseline for classifying SciFact claim/evidence pairs as
> supporting or contradicting a scientific claim.

In scope for this stage:
- Confirm the primary dataset, its access path, schema, label space, splits,
  and license.
- Confirm the anchor paper and extract the task definition and any reported
  baseline framing.
- Shortlist lightweight, CPU-bounded supervised methods and the libraries that
  implement them (feature extractors + linear classifiers).
- Define the evaluation resource boundary (which split is scored, which metric).
- Produce a `resources.md` (or equivalent) deliverable that downstream stages
  (experiment design / execution) can consume without re-searching.

Out of scope for this stage (deferred to later stages): downloading and
materializing the data, training models, running experiments, or producing
result tables. **No such execution work is done in planning mode.**

## 2. Current workspace state and assumptions

- Fresh workspace. `resource_finder` is the only stage and is `in_progress`
  (`.neurico/pipeline_state.json`).
- Whiteboard / `research_state.json` is empty (no prior hypotheses, findings,
  decisions). No prior finalized HITL ideas.
- `plans/`, `artifacts/`, `results/` exist but are empty.
- No `proposal.md`/`planning.md` in the workspace; the research spec supplied in
  the invocation prompt is the authoritative context.
- Budget = 0 → **CPU-only, no paid APIs, no GPU, free/open resources only.**
  Reproducibility on commodity CPU is a first-class requirement.

Assumptions (to be confirmed during execution, flagged if they break):
- Network access to Hugging Face Hub and the SciFact GitHub repo is available
  in the execution stage for data download.
- `scikit-learn` + `datasets` (HF) are installable offline-friendly, pure-CPU
  dependencies.

## 3. Verified evidence gathered during planning

Light, planning-level verification of the two anchor resources (not full
execution):

- **Anchor paper** — Wadden et al., 2020, "Fact or Fiction: Verifying
  Scientific Claims", EMNLP (aclanthology.org/2020.emnlp-main.609/). ~1.4K
  expert-written claims paired with evidence-containing abstracts; evidence
  annotated at the **rationale/sentence** level with labels; the origin of the
  SciFact dataset. Defines the label-prediction and rationale-selection tasks.
- **Primary dataset** — `huggingface:bigbio/scifact`. Relevant config
  `scifact_labelprediction_bigbio_pairs` (~11.4k claim/rationale **pairs**)
  directly matches the "claim/evidence pair classification" framing. Companion
  configs: `scifact_rationale_bigbio_pairs` (~11.4k), `scifact_claims_source`
  (~1.41k), `scifact_corpus_source` (~5.18k abstracts).
  - Label space: **SUPPORT / CONTRADICT / NOINFO** (3-way at the label-
    prediction level).
  - Splits: train 809 / validation 300 / **test 300 with labels withheld**.
  - License: **cc-by-nc-2.0** (Creative Commons Attribution-NonCommercial) —
    research use OK, no commercial use.

## 4. Intended artifacts to create or update (in the execution stage)

- `resources.md` — the primary deliverable: dataset card summary, access
  path/config choice, schema, splits, label space, license, method shortlist,
  library versions, and the evaluation boundary.
- Optionally a small `references.bib` seeded with the anchor paper (via the
  citation-manager skill) for downstream paper-writing.
- Whiteboard/research_state updates recording the confirmed dataset + method
  shortlist (done by the appropriate stage worker, not in planning).

_None of these are written now — planning mode writes only this plan file._

## 5. Step-by-step execution plan (for the execution stage)

1. **Confirm dataset access.** Load `bigbio/scifact`, config
   `scifact_labelprediction_bigbio_pairs`; verify schema (claim text, evidence/
   rationale text, label), split sizes, and that train+validation carry labels.
   Record any discrepancy vs the planning-verified numbers.
2. **Fix the evaluation boundary.** Because test labels are withheld, score on
   the **validation split** (300). If a held-out test is later needed, carve it
   from train; never assume public test labels.
3. **Lock the task framing** (see §6 decision): primary = binary
   SUPPORT-vs-CONTRADICT on evidence-bearing pairs (matches the hypothesis
   wording); secondary = full 3-way label prediction incl. NOINFO for
   comparability with the SciFact literature. Document class balance for each.
4. **Shortlist lightweight CPU methods:** TF-IDF (word + char n-grams) feeding
   Logistic Regression and Linear SVM as the primary baselines; Multinomial /
   Complement Naive Bayes as a cheap secondary. All `scikit-learn`, single-CPU,
   deterministic with a fixed seed. Note (but do not require) an optional
   small static-embedding + linear head as a stretch comparison.
5. **Pin the metric set:** macro-F1 as headline (class imbalance expected),
   plus per-class precision/recall/F1 and accuracy. Aligns with SciFact
   label-prediction reporting conventions.
6. **Record library/tooling:** `datasets`, `scikit-learn`, `scipy`/`numpy`;
   capture versions for reproducibility.
7. **Write `resources.md`** consolidating the above; hand off.

## 6. Decision / evidence criteria (autonomous — C-level)

Handle autonomously, logging a C-level idea, when the choice follows stated
research intent and standard practice:
- **Task framing:** binary SUPPORT-vs-CONTRADICT primary (follows the
  hypothesis' "supporting or contradicting" wording) with 3-way reported as
  secondary. Criterion: hypothesis wording is explicit → not an override of
  intent.
- **Evaluation split:** validation split, because test labels are provably
  withheld. Criterion: dataset property, no ambiguity.
- **Method shortlist:** TF-IDF + linear classifiers. Criterion: strictly
  CPU-bounded, reproducible, standard lightweight baselines; satisfies budget=0.
- **Metric:** macro-F1 headline + per-class + accuracy. Criterion: standard for
  imbalanced multi-class text classification.
- **License handling:** proceed under cc-by-nc-2.0 for research use; record the
  non-commercial restriction. Criterion: research context, no commercial use.

## 7. Escalation criteria (manager / human feedback)

Escalate only when proceeding would change research scope, evaluation meaning,
artifact boundaries, or licensing/access assumptions:
- If the manager/human wants the **primary** reported task to be 3-way label
  prediction (not the binary framing) — this changes evaluation meaning and
  headline comparability. Default proceeds binary-primary; flagging for
  confirmation because it touches evaluation meaning.
- If a different/additional dataset (e.g., HealthVer, FEVER, or the original
  SciFact GitHub release instead of the bigbio port) should be primary.
- If the cc-by-nc-2.0 non-commercial restriction conflicts with any intended
  downstream/commercial use.
- If execution-stage network access to HF/GitHub is unavailable and a mirror or
  bundled copy must be sanctioned.

## 8. Known risks, gaps, stop conditions

- **Withheld test labels** → cannot report official test-set numbers; validation
  is the scored split. (Mitigated in plan.)
- **Class imbalance** — NOINFO (and the SUPPORT/CONTRADICT split) may be
  skewed; macro-F1 + per-class reporting mitigates misleading accuracy.
- **bigbio port fidelity** — the bigbio schema is a port; confirm labels/counts
  against the original SciFact release if numbers look off. Stop condition:
  if the label-prediction pairs config lacks usable labels on train/val, fall
  back to the original SciFact GitHub release and re-plan the loader.
- **Small data** (809 train claims → pair-level ~11.4k) limits model capacity;
  consistent with lightweight-baseline intent, not a blocker.
- Stop condition for this stage: escalate rather than guess if any §7 item is
  triggered.

## 9. Current progress

- [x] Planning complete — workspace state assessed, anchor paper + primary
  dataset verified, task framing / eval boundary / method shortlist / metrics
  decided, risks and escalation criteria enumerated.
- [x] C-level ideas logged (dataset property, constraint/risk, task-framing
  decision).
- [x] Manager review of this plan (approved — idea I4).
- [x] Human plan approval (idea I5, approve).
- [x] **Execution stage complete.**

### Execution log (2026-07-21)

- [x] Isolated env: `uv venv` (.venv, Py 3.12) + `pyproject.toml`
  (`[tool.uv] package=false`); installed datasets, scikit-learn 1.9.0, pandas,
  numpy, scipy, pypdf, requests. All CPU-only.
- [x] **Dataset confirmed** (step 1): loaded `bigbio/scifact` /
  `scifact_labelprediction_bigbio_pairs` from cache (HF Hub offline; needed
  configs cached). Saved to `datasets/scifact_labelprediction/data/`
  via `save_to_disk`. Verified schema (text_1=claim, text_2=evidence,
  label∈{SUPPORT,CONTRADICT,NOINFO}). **Corrected the split numbers**: the
  planning "809/300/300" figures are CLAIM-level (verified via
  `scifact_claims_source`); the PAIR-level primary config is train 8358 /
  val 3078 with **no test split** (test labels withheld). Label dist ~88%
  NOINFO; binary SUP-vs-CON subset = 957 train / 338 val. Logged as idea **I6**.
- [x] **Eval boundary fixed** (step 2): validation split is the scored split
  (no test split exists in this config). Consistent with plan.
- [x] **Task framing locked** (step 3): binary SUPPORT-vs-CONTRADICT primary,
  3-way secondary — per approved idea I3/I5.
- [x] **Method shortlist + metrics** (steps 4-5): recorded in `resources.md` /
  `literature_review.md` (TF-IDF + LogReg/LinearSVC primary, NB secondary,
  trivial floors; macro-F1 headline + per-class + accuracy).
- [x] **Anchor paper** downloaded + deep-read (Table 3 anchors: claim-only 44.5,
  abstract-only 53.3, RoBERTa-large 75.7). Logged as idea **I7**.
- [x] **Reference code** cloned: `code/allenai_scifact/` (VERISCI) — reference
  only (heavy torch/transformers; not run). `.gitignore` excludes it.
- [x] **Deliverables written**: `literature_review.md`, `resources.md`,
  `papers/README.md`, `datasets/README.md` (with download instructions),
  `datasets/.gitignore`, `code/README.md`, `references.bib`.
- [x] No plan §7 escalation triggers hit; all choices stayed within approved
  scope, so no idea was raised.
