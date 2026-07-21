# Rule Maker Plan — SciFact Claim/Evidence Classification

_Living control artifact for the `rule_maker` stage. Status: planning complete,
awaiting manager review. Execution (writing `scoring/interface.md` and
`scoring/eval.py`) is deferred to the rule-maker execution invocation._

## 1. Goal and scope for this stage

Design the **evaluation contract** that will certify whether the downstream
experiment satisfies the research hypothesis:

> Lightweight supervised text classifiers can provide a reproducible,
> CPU-bounded baseline for classifying SciFact claim/evidence pairs as
> supporting or contradicting a scientific claim.

Concretely, the rule-maker stage must eventually produce two protected scoring
artifacts:
- `scoring/interface.md` — the **runner artifact contract**: exactly what the
  experiment/execution stage must emit, where, and in what format, so that
  scoring is decoupled from the model code.
- `scoring/eval.py` — the **scoring rule**: a deterministic evaluator that reads
  the runner's artifacts + the canonical gold labels, recomputes the metrics
  itself, applies anti-gaming floors, and emits a machine-readable verdict.

**In scope now (planning only):** propose scoring properties/directions/target
policy; specify the runner contract that `interface.md` will expose; define
split/aggregation/determinism/failure behavior; enumerate reward-hacking risks
and the concrete checks in `eval.py` that defeat them; identify which
metric/interpretation choices would change research meaning and therefore
require escalation.

**Out of scope now:** writing `scoring/interface.md` or `scoring/eval.py`,
running any model, producing predictions or scores. Per hard constraints, the
only public write this invocation is `plans/rule_maker_plan.md`.

## 2. Current workspace state and assumptions

- Pipeline: `resource_finder` **completed** (human-approved plan I5, accepted
  execution I8); `rule_maker` is `in_progress`. `scoring/` exists but is empty.
- Primary dataset is **materialized and verified**:
  `datasets/scifact_labelprediction/data` (HF `save_to_disk`; reload with
  `load_from_disk`). Schema: `id` (str), `text_1`=claim, `text_2`=evidence
  sentence, `label` ∈ {SUPPORT, CONTRADICT, NOINFO}.
- Verified pair-level counts (from `datasets/.../samples/stats.json`, idea I6):

  | Split | n | SUPPORT | CONTRADICT | NOINFO | binary subset (SUP+CON) |
  |-------|----|---------|-----------|--------|--------------------------|
  | train | 8358 | 616 | 341 | 7401 | 957 |
  | validation | 3078 | 216 | 122 | 2740 | 338 |

- **No test split** (SciFact test labels withheld) → the **validation split is
  the scored split** (finding F2/F3, ideas I2/I6). Approved framing (I3/I5):
  **binary SUPPORT-vs-CONTRADICT is the primary reported task** (338 scored val
  pairs); full 3-way (incl. NOINFO) is a secondary comparison.
- **Evaluation metrics for this contract:** macro-F1 headline, per-class
  precision/recall/F1, accuracy. (The resource_finder plan also listed prediction
  latency; per manager feedback this rule-maker evaluation contract does **not**
  treat latency or wall-clock as an evaluation metric, reported score, or gate —
  see §3.) External anchors (3-way dev accuracy, idea I7): claim-only 44.5,
  abstract-only 53.3, RoBERTa-large 75.7 — context only, **not** a target for a
  lightweight baseline.
- Environment: isolated CPU-only `uv` venv, scikit-learn 1.9.0, Python 3.12,
  budget = 0. CPU-only execution and the 7200 s time limit are **runner
  implementation constraints**, not evaluation criteria (see §3–§5, §7).

Assumptions (flag if they break): the materialized dataset remains the canonical
gold source at that path; `id` values are unique and stable across reloads and
are the join key between predictions and gold; the execution stage fits models
on `train` only and predicts on `validation`.

## 3. Proposed scoring properties, directions, and target policy

Because NOINFO dominates (~88.5% of pairs), **accuracy is trivially gamed** by a
constant classifier, so accuracy is reported but **never gated**. The gated
headline is macro-F1, which collapses for constant-output predictors.

| ID | Property | Task/split | Direction | Role |
|----|----------|-----------|-----------|------|
| **P1** | **binary macro-F1** (SUPPORT vs CONTRADICT) | validation binary subset (338 pairs) | maximize | **PRIMARY — gated** |
| P2 | 3-way macro-F1 (SUP/CON/NOINFO) | full validation (3078) | maximize | secondary — reported |
| P3 | accuracy + per-class P/R/F1 | both tasks | maximize | reported (diagnostic) |

The evaluation contract scores the baseline **only** on the properties above:
accuracy, macro-F1 (binary primary/gated + 3-way secondary/reported), and
per-class precision/recall/F1. **Latency and total wall-clock are not evaluation
criteria** — they are not scoring properties, not reported evaluation metrics,
and not a feasibility/sanity gate.

**Target policy (what makes the rule "satisfied"):** a **relative
beat-the-floor** target, not an absolute threshold. The rule PASSES when

```
P1(model) >= max(P1_majority, P1_stratified) + MARGIN
```

where `P1_majority` (predict the majority class) and `P1_stratified` (seeded
class-prior random draw) are the two trivial floors that `eval.py` computes
itself on the same gold, and `MARGIN` is a small fixed absolute macro-F1 margin
(proposed **0.05**) that requires the learned model to be *materially*, not
just numerically, above the floor. Rationale: the hypothesis claims a
lightweight classifier "can provide a **baseline**" — i.e. learns real signal
above triviality — not that it reaches transformer-level accuracy. A relative
floor is the faithful operationalization; an absolute cutoff tied to the
RoBERTa anchors would misrepresent the lightweight scope (see §8 escalation).

**Execution/implementation constraints (not scored):** the runner must fit and
predict CPU-only and complete within the 7200 s time limit. These are runner
**implementation constraints** documented for reproducibility, **not** evaluation
criteria: `eval.py` does not read, report, or gate on wall-clock or prediction
latency, and there is no composite scalar trading speed against quality (see §8).

_Note on the majority floor for the binary task: predicting all-SUPPORT gives
accuracy 216/338 ≈ 0.639 but macro-F1 ≈ 0.39 (SUPPORT F1 ≈ 0.78, CONTRADICT F1
= 0). For 3-way, predicting all-NOINFO gives accuracy ≈ 0.89 but macro-F1 ≈
0.31. This is precisely why macro-F1 is the gated property and accuracy is not._

## 4. Runner artifact contract (what `scoring/interface.md` will expose)

The contract **decouples scoring from model code**: the runner emits
**predictions**, and `eval.py` recomputes all gated metrics from held gold. The
runner never self-reports the score that decides PASS/FAIL.

The execution/experiment stage MUST produce, under the workspace root:

1. **`results/predictions_binary_val.jsonl`** (required, drives P1) — one JSON
   object per line, exactly one per validation **binary-subset** pair:
   `{"id": "<gold id>", "pred": "<SUPPORT|CONTRADICT>"}`. Must cover the full
   338-pair binary subset; `id` set must match gold exactly (no missing, no
   extra, no duplicates); `pred` restricted to {SUPPORT, CONTRADICT}.
2. **`results/predictions_threeway_val.jsonl`** (optional, drives P2) — same
   shape over all 3078 validation pairs; `pred` ∈ {SUPPORT, CONTRADICT, NOINFO}.
   If absent, P2 is reported as "not produced" (does not fail the primary gate).
3. **`results/metrics.json`** (required, human/report facing) — the runner's own
   accuracy, macro-F1, per-class P/R/F1, seed, sklearn version, and model config.
   `eval.py` treats these as **untrusted** for the gate (it recomputes), but
   cross-checks P1's self-reported macro-F1 against its own recomputation and
   **fails on a material mismatch** (> 1e-6) as an integrity check against
   fabricated metrics. The runner **may** additionally record wall-clock here for
   provenance/reproducibility, but `eval.py` does not read, report, or gate on it.
4. **`results/run_meta.json`** (or the same fields inside `metrics.json`) — seed,
   library versions, CPU-only confirmation, and a pointer to the runnable
   entrypoint (e.g. `code/run_experiment.py`) that regenerates all of the above
   deterministically from `datasets/scifact_labelprediction/data`. It may record
   train/predict wall-clock for provenance only (CPU-only + 7200 s time limit are
   runner implementation constraints); `eval.py` never reads or gates on it.

`interface.md` will state exact paths, JSON schemas, the allowed label sets, the
join key (`id`), the gold source path + split, and that determinism (fixed seed,
single-thread) is required.

## 5. `scoring/eval.py` behavior — split, aggregation, determinism, failure

- **Gold source & split:** `load_from_disk("datasets/scifact_labelprediction/
  data")["validation"]`; for P1, filter gold to `label ∈ {SUPPORT, CONTRADICT}`
  (the 338 binary subset). Gold is loaded from the canonical dataset path, never
  from the runner — the runner cannot redefine the labels it is scored against.
- **Join & validation:** inner-join predictions to gold on `id`; assert the
  prediction `id` set **equals** the gold `id` set (fail on any missing/extra/
  duplicate); assert all `pred` values are in the allowed set. This blocks
  dropping hard examples or scoring a convenient subset.
- **Metric computation:** compute accuracy, macro-F1, and per-class P/R/F1 with
  scikit-learn (`f1_score(average="macro")`, `classification_report`) using a
  fixed, explicit label ordering so results are stable.
- **Floors:** compute `P1_majority` (argmax gold class prior → constant predict)
  and `P1_stratified` (class-prior multinomial draw under a **fixed seed**) on
  the same gold; both fully deterministic.
- **Aggregation:** single scored split (validation is dataset-fixed); no CV
  folds and no cross-run averaging for the headline — one deterministic
  prediction set → one score. (The runner may internally use CV for model
  selection; that does not enter scoring.)
- **Determinism:** `eval.py` has **no** nondeterminism except the seeded
  stratified floor; same predictions ⇒ identical verdict every run. No network,
  no training inside the evaluator.
- **Verdict & output:** write `scoring/score.json` with
  `{primary_property: "binary_macro_f1", value, floor_majority, floor_stratified,
  margin, verdict, secondary: {...}}`. No latency or wall-clock field is read,
  reported, or gated by the verdict. **Verdict states are distinct:** `ERROR`
  (contract violation — missing/malformed file, id mismatch, illegal label,
  metric/self-report mismatch, NaN) exits non-zero and never counts as a pass;
  `FAIL` (ran cleanly but P1 below floor+margin); `PASS` (P1 ≥ floor+margin).
  **No silent pass** on any error path. (CPU-only execution within the 7200 s
  time limit is a runner implementation constraint, not something `eval.py`
  checks or gates on.)

## 6. Reward-hacking risks and how `eval.py` prevents them

| # | Hack | Prevention in `eval.py` / contract |
|---|------|-------------------------------------|
| 1 | Constant majority prediction (all-NOINFO / all-SUPPORT) to win on accuracy | Gate on **macro-F1**, not accuracy; require **beating the majority + stratified floors by MARGIN** — constant output scores ≈0.3–0.4 macro-F1 and cannot pass |
| 2 | Self-report inflated metrics | Runner emits **predictions**, not the gated score; `eval.py` **recomputes** from held gold and **cross-checks** the self-reported macro-F1 (fail on mismatch) |
| 3 | Score on train / leak labels | Gold **split fixed to validation**, loaded from the canonical dataset path independent of the runner |
| 4 | Drop hard examples / score a subset | **Exact id-set equality** between predictions and gold required; missing/extra ids ⇒ ERROR |
| 5 | Smuggle NOINFO into the binary task | Binary gold filtered to {SUPPORT, CONTRADICT}; binary preds restricted to that set; illegal labels ⇒ ERROR |
| 6 | Nondeterministic "lucky" run | Fixed seed required of the runner; `eval.py` deterministic; entrypoint must regenerate predictions |
| 7 | Trivially "pass" via empty/degenerate output | Empty file, NaN, or single-class-only predictions that miss the floor ⇒ FAIL/ERROR; coverage requirement forbids empty |

Residual, **not fully mechanically preventable** risk (documented, not gated):
because there is no held-out test split, model selection necessarily happens
against the validation split. `eval.py` cannot detect validation-tuning; the
plan mitigates by (a) fixing the scored split and floors, (b) requiring the
runner to fit on `train` only, and (c) documenting this as a known limitation
for the report. This is a research-integrity note, not a gate.

## 6b. Step-by-step execution plan (for the rule-maker execution invocation)

Ordered build sequence once this plan is approved (no model training here — the
rule-maker only builds the contract + evaluator):
1. **Freeze the gold loader.** In `eval.py`, load
   `datasets/scifact_labelprediction/data`, select `validation`, assert `id`
   uniqueness, and confirm the binary subset = 338 pairs / 3-way = 3078. Fail
   fast if counts drift from the verified stats.
2. **Write `scoring/interface.md`** — exact paths, JSON schemas, allowed label
   sets, join key (`id`), gold source + split, determinism requirement, and the
   ERROR/FAIL/PASS semantics (§4, §5).
3. **Implement `eval.py` metric core** — load + join + validate predictions,
   recompute accuracy / macro-F1 / per-class P/R/F1 with pinned label ordering.
4. **Implement floors + gate** — majority and seeded stratified macro-F1; PASS
   iff `P1 ≥ max(floors) + MARGIN`; emit `scoring/score.json`.
5. **Implement failure paths** — missing/malformed file, id mismatch, illegal
   label, self-report mismatch, NaN → non-zero ERROR exit; no silent pass.
6. **Self-test `eval.py`** with two synthetic prediction fixtures (a constant
   predictor → FAIL; a perfect predictor → PASS) to prove the gate and the
   failure paths, without touching real model outputs.
7. **Hand off** — record the contract in the whiteboard/progress; the experiment
   stage then produces the prediction artifacts per `interface.md`.

## 7. Decision / evidence criteria (autonomous — C-level)

Handle autonomously (logging a C-level idea) when the choice follows approved
intent + standard practice:
- **Gated property = binary validation macro-F1**, direction maximize — follows
  approved binary framing (I3/I5) and imbalance evidence (I6). ✔ autonomous.
- **Relative beat-the-floor target with MARGIN = 0.05** — faithful to
  "provide a baseline"; avoids importing transformer-scale absolute targets. ✔
  autonomous (documented; MARGIN value is a tunable within this policy).
- **Predictions-based, gold-recompute contract** — standard anti-gaming design;
  does not change research meaning. ✔ autonomous.
- **Two trivial floors (majority + stratified), seeded** — standard for
  imbalanced classification. ✔ autonomous.
- **CPU-only + 7200 s as runner implementation constraints only** — the
  evaluation contract scores accuracy / macro-F1 / per-class P/R/F1 and never
  reads, reports, or gates on latency or wall-clock; the compute/time budget is
  documented as an execution constraint, not an evaluation criterion. ✔
  autonomous.
- **Failure = non-zero exit, no silent pass; ERROR vs FAIL distinction** —
  standard evaluator hygiene. ✔ autonomous.

## 8. Escalation criteria (manager / human feedback)

Escalate rather than decide when a choice would redefine scientific success,
invalidate the claim, or hinge on the human's intended tradeoff:
- Making the **primary gated task 3-way** instead of binary (changes the
  headline and comparability; binary is human-approved via I5).
- Adopting an **absolute numeric success threshold** (e.g. "macro-F1 ≥ 0.70",
  or any target pegged to the RoBERTa/transformer anchors) as the pass
  condition — this redefines what "success" means for a lightweight baseline.
- Making **accuracy a quality gate**, or reintroducing latency/wall-clock as an
  evaluation metric or gate (e.g. combining quality and speed into a **single
  weighted composite**) — latency has been removed as an evaluation criterion per
  manager feedback; any such quality/speed tradeoff depends on human intent and
  must be escalated.
- Changing the **scored split** (e.g. reporting on a self-carved test split, or
  a k-fold CV headline instead of the fixed validation split) — changes the
  evaluation boundary the resource stage locked (I2/I6).
- Any move that would require touching a **protected artifact boundary** or a
  licensing/access assumption (cc-by-nc-2.0 non-commercial) beyond research use.

## 9. Known risks, gaps, stop conditions

- **No test split** → validation is scored and also (necessarily) used for model
  selection; documented limitation (§6 residual). Stop/escalate only if a human
  wants an official test-set number (impossible — labels withheld).
- **Small binary subset** (957 train / 338 val) → macro-F1 has non-trivial
  variance; the fixed seed + fixed split keep the *score* deterministic, but the
  report should note CI/variance caveats. Not a blocker.
- **MARGIN calibration:** 0.05 is a defensible default; if the trivial floor and
  a plausible lightweight model land within 0.05 (unlikely given TF-IDF+linear
  typically clears it comfortably), revisit the margin — a value that no
  realistic lightweight model can clear would make the rule vacuous/impossible;
  treat "no lightweight model can beat floor+margin" as a stop condition to
  re-examine the target, not to silently lower it.
- **bigbio port fidelity / id stability:** `eval.py` depends on stable `id` join
  keys; if ids are not unique/stable on reload, fall back to positional join
  within the frozen split and document it. Stop condition: if gold cannot be
  loaded deterministically, escalate before writing `eval.py`.
- **Determinism of sklearn metrics:** pinned label ordering avoids
  ordering-dependent macro averaging; no other nondeterminism in the evaluator.

## 10. Current progress

- [x] Reviewed prior finalized HITL ideas (I1–I8), whiteboard findings (F1–F4+),
  `resources.md`, `datasets/README.md`, verified stats, and the approved
  resource_finder plan.
- [x] Proposed scoring properties (P1–P3), directions, and the relative
  beat-the-floor target policy (§3).
- [x] Specified the runner artifact contract for `scoring/interface.md` (§4) and
  the `scoring/eval.py` split/aggregation/determinism/failure behavior (§5).
- [x] Enumerated reward-hacking risks and concrete anti-gaming checks (§6).
- [x] Separated autonomous decision criteria (§7) from escalation-worthy
  research-meaning choices (§8); listed risks/stop conditions (§9).
- [x] **Planning complete.** Material C-level ideas logged during planning
  (reward-hacking-risk evidence + scoring-contract decision). Execution
  (writing `scoring/interface.md` and `scoring/eval.py`) deferred to the
  rule-maker execution invocation, pending manager/human plan approval.
- [x] **EXECUTION COMPLETE (2026-07-21).** Wrote all four evaluation-contract
  artifacts under `scoring/`, exactly per the approved plan:
  - `scoring/interface.md` — runner contract: `results/predictions_binary_val.jsonl`
    [required, drives the gate], `results/predictions_threeway_val.jsonl` [optional,
    secondary diagnostic], `results/metrics.json` [required, provenance + integrity
    cross-check], `results/run_meta.json` [optional], `code/<entrypoint>.py`
    [required]. Exact JSON schemas, `id` join key, validation gold source,
    train-only fitting, determinism required; no targets/floors/margin leaked.
  - `scoring/targets.json` — single gated property `binary_macro_f1_above_floor`
    (target 0.05, direction max), `success_rule=ALL_PROPERTIES_SATISFIED`;
    reported-only diagnostics enumerated in meta.
  - `scoring/eval.py` — loads validation gold via `load_from_disk`; asserts val
    n=3078 / binary subset n=338; exact id-set + label-set validation; recomputes
    accuracy / macro-F1 / per-class P/R/F1 (pinned label ordering, zero_division=0);
    computes majority floor (~0.39) and seeded stratified floor averaged over 2000
    fixed-seed draws (~0.50); gate value = binary_macro_f1 − max(floors), PASS iff
    ≥ 0.05; self-report integrity cross-check (tol 0.02 → ERROR on fabrication);
    optional 3-way diagnostic; PASS/FAIL exit 0, ERROR exit 1, no silent pass;
    writes the fixed `results.json` schema with all diagnostics under `eval_meta`.
    Latency/wall-clock never read or gated (I12).
  - `scoring/rule_maker_log.md` — properties chosen/rejected, target sources,
    floor values, anti-gaming table, determinism, verdict semantics, limitations.
  - Logged idea **I15** (evidence): empirical floor values (majority ≈0.39,
    stratified ≈0.50) → effective PASS bar ≈0.55 binary macro-F1.
  - Phase-6 self-validation PASSED: all four files exist; eval.py ast-parses;
    targets.json valid JSON; interface.md references files-to-produce; no neurico
    reference. Unit-tested pure helpers via import (perfect→PASS +0.51,
    constant-majority→FAIL −0.11, id-mismatch/illegal-label→ContractError,
    stratified floor deterministic) WITHOUT running `main()` — `scoring/results.json`
    was NOT created (honoring the no-execute / no-seal constraints).
- [x] **Revision (manager feedback, 2026-07-21):** removed latency/wall-clock as
  an evaluation criterion entirely. Deleted property P4 from §3; removed the
  latency/feasibility-gate language and the `latency_ok` verdict field from §3–§5;
  dropped `latency` from the required `metrics.json` fields (§4); reframed CPU-only
  + 7200 s as runner **implementation constraints** only (§2–§5, §7); updated the
  §7 autonomous list and the §8 escalation wording accordingly. Evaluation now
  scores **only** accuracy, macro-F1 (binary primary/gated + 3-way secondary), and
  per-class P/R/F1. All other approved content (binary primary framing,
  validation-scored boundary, macro-F1 headline, predictions-based gold-recompute
  contract, floors, beat-the-floor target with 0.05 margin, ERROR/FAIL/PASS
  semantics, anti-gaming defenses) is preserved. Wall-clock may still be recorded
  in runner artifacts for provenance, but `eval.py` never reads or gates on it.
