# Experiment Runner Plan — SciFact Claim/Evidence Classification

Living control artifact for the `experiment_runner` stage. **This revision plans the
approved single-variable head-regularization attempt** off the accepted frozen-MiniLM
frontier node (0569443): **extend the train-only grouped-CV `C` grid downward below the
current winner 0.1** and let the *unchanged* selection rule pick `C`. Everything else —
representation, encoder, head family, split, framing, gate — is held fixed. Written in
**plan mode**; no stage execution or public deliverables are produced in this invocation.
The only write in this planning invocation is this file.

Approved proposal: I49 (multi-change, returned by human) → **I52 single-variable proposal**
→ manager-legal **I53** → **human-approved I54**. The human's I51 directive was explicit:
isolate exactly one variable (extend the `C` grid below 0.1), keep `class_weight="balanced"`,
keep the default 0.5 threshold, no `StandardScaler`.

Related HITL ideas (via `hitl-view-ideas`): floor math + effective gate **I15** (majority
~0.390, stratified ~0.500, effective PASS bar ~0.55); grouped-CV-by-claim leakage fix **I20**;
frozen-embedding direction **I24**; only MiniLM cached offline / no other encoder downloadable
**I28/I32**; the accepted MiniLM result **I46** (binary macro-F1 0.5022, C=0.1 won at the grid's
smallest value, grouped-CV rising monotonically as C shrank: 0.582 / 0.508 / 0.486 / 0.449);
frontier-node acceptance **I47**; the single-variable proposal **I52** and its human admission
**I54**. Planning decision **I55** (pre-registered *bounded* downward extension + no adaptive
chasing / degeneracy honesty) is introduced here.

---

## 1. Goal and scope for this stage

**Goal.** Execute the human-approved single-variable change: **extend `BINARY_C_GRID` to
include values below 0.1** (add `0.01, 0.02, 0.05` to the existing `{0.1, 0.5, 1.0, 5.0}`),
select `C` by the **same, unchanged** StratifiedGroupKFold-by-claim grouped-CV rule (max mean
grouped-CV binary macro-F1, deterministic tie-break), refit the winner on the full binary train
split, predict validation **once**, and regenerate all scorer-required artifacts deterministically
and offline. Measure whether the possibly-smaller selected `C` lifts validation binary macro-F1
above the parent node's **0.5022** and moves `binary_macro_f1_above_floor` (currently ≈ +0.0021)
toward the +0.05 target.

**In scope (execution invocation, not this one):**
- Edit exactly one line of `code/run_experiment.py`:
  `BINARY_C_GRID = (0.1, 0.5, 1.0, 5.0)` → `BINARY_C_GRID = (0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 5.0)`.
  `select_binary_C(...)` and its tie-break `(-mean, std, C)` stay **byte-for-byte unchanged**.
- Re-run the existing deterministic offline pipeline (MiniLM already installed, I45) and
  regenerate `results/predictions_binary_val.jsonl` (gated), `results/metrics.json`,
  `results/predictions_threeway_val.jsonl`, `results/run_meta.json`.
- Update `REPORT.md` and `papers/scifact_baseline.tex`: single-variable comparison
  (extended-C selection vs the fixed-grid MiniLM node 0.5022), new selected `C`, full
  extended C-grid CV table, per-class metrics, confusion matrix.
- `code/<entrypoint>.py` wrapper stays unchanged (delegates to `run_experiment.py`).

**Out of scope / forbidden (per I51/I54 "keep fixed" + prior guardrails):**
- **Any** head-level change other than the `C`-grid values: no `StandardScaler`/feature
  standardization, no `class_weight` search (keep `class_weight="balanced"`), no
  decision-threshold selection (keep default 0.5), no solver change, no `max_iter` change
  unless required purely for convergence (see §8).
- Any change to the representation (frozen `all-MiniLM-L6-v2`, manual mean-pool + L2-norm,
  fixed 1152-d `[u ; v ; |u−v|]`), the encoder, pooling, or preprocessing.
- **Adaptive** grid chasing: no re-extending the grid downward mid-attempt if the new winner
  again sits at the boundary (I55). One fixed bounded grid, one selection, one prediction.
- Changing the task, scored split (validation), binary-primary framing, or the gated metric;
  fitting/tuning/thresholding on validation.
- Modifying anything under `datasets/`; reading/editing sealed scorer internals
  (`scoring/eval.py`, `scoring/targets.json`, `scoring/results.json`); GPU; paid API; network
  at run time. Re-running resource finding; modifying `scoring/interface.md`.
- Touching the un-gated 3-way TF-IDF diagnostic (left exactly as-is, I42).

---

## 2. Current workspace state and assumptions

**Verified during planning (read-only reconnaissance):**
- `code/run_experiment.py` is the accepted MiniLM runner. `BINARY_C_GRID = (0.1, 0.5, 1.0, 5.0)`
  at **line 112** is the single knob to change. `select_binary_C()` (lines 399–431) runs
  `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by claim, scores
  mean macro-F1 per `C`, and sorts by `(-mean, std, C)` — a deterministic tie-break that, on a
  boundary win, prefers the smallest `C`. The encoder/pooling/interaction are all fixed and
  **not** part of the search (confirmed in the function docstring).
- `results/metrics.json` records the parent selection: `binary_best` `C=0.1`,
  `cv_macro_f1_mean=0.5820 ± 0.0471`; full parent `binary_C_grid` CV means
  `{0.1:0.582, 0.5:0.508, 1.0:0.486, 5.0:0.449}` — **monotone decreasing in C**, so the
  optimum plausibly lies below 0.1 (I46). Validation binary macro-F1 = 0.5022 (SUPPORT F1
  0.571, CONTRADICT F1 0.433), accuracy 0.512. 3-way TF-IDF diagnostic: acc 0.848, macro-F1 0.383.
- MiniLM inference runtime (`torch 2.13.0` + `transformers 5.14.1`) is already installed in
  `.venv` and loads offline (`local_files_only=True`); the accepted run was deterministic and
  byte-identically reproducible (I45/I46). So this attempt requires **no** new install and
  **no** feasibility gate — only a grid edit + re-run.
- `code/<entrypoint>.py` is the thin wrapper (keep unchanged). `scoring/interface.md` matches
  the stage-prompt protocol. Sealed scorer files were **not** opened.

**Assumptions:**
- MiniLM CPU forward under `eval()`/`no_grad()`, single-thread, float32, fixed id-sorted encode
  order remains deterministic → byte-identically-scored regeneration holds (already demonstrated
  for the parent run).
- The scorer inner-joins on `id` and recomputes all metrics; the runner must emit the exact gold
  binary id set (338) and full 3-way id set (3078) — no missing/extra/duplicate.
- Encoding cost is unchanged from the parent (~225 s CPU); adding three `C` points to a 5-fold
  grouped CV over 957 train pairs is trivial. Well within the 7200 s budget.
- Very small `C` heavily shrinks the LogReg coefficients toward a balanced-prior (near-constant)
  predictor; the grouped-CV rule will only select such a point if it maximizes mean grouped-CV
  macro-F1 on **train** — its effect on **validation** is exactly what this attempt measures
  (not assumed).

---

## 3. Intended artifacts to create or update

| Path | Required by scorer | Action |
|---|---|---|
| `code/run_experiment.py` | yes | **Modify one line**: extend `BINARY_C_GRID` to `(0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 5.0)`. Selection logic, encoder, representation, 3-way path all unchanged. |
| `code/<entrypoint>.py` | yes | Unchanged (delegating wrapper). |
| `results/predictions_binary_val.jsonl` | yes | **Regenerate** — 338 `{id,pred}` over gold binary subset; drives the gate. |
| `results/metrics.json` | yes | **Regenerate** — binary accuracy/macro-F1/per-class + 3-way + seed + versions + `model` (selected `C`) + **full extended `binary_C_grid` CV records**. Provenance/integrity cross-check only. |
| `results/predictions_threeway_val.jsonl` | optional | **Regenerate** — 3078 `{id,pred}` from the unchanged TF-IDF 3-way head (I42). Expected identical to parent. |
| `results/run_meta.json` | optional | **Regenerate** — seed, CPU-only, offline flags, encoder id, runtime versions, extended grid, entrypoint pointer. |
| `REPORT.md` | (idea output) | **Update** — single-variable comparison vs the fixed-grid MiniLM node (0.5022): new selected `C`, extended C-grid CV table, per-class + confusion, error analysis, limitations. |
| `papers/scifact_baseline.tex` (+ `references.bib`) | (idea output) | **Update** — consistent with the report. |

All prediction/metric writes are `results/`-scoped. No `datasets/` writes.

---

## 4. Method design (what the modified runner will do)

**Only change.** `BINARY_C_GRID = (0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 5.0)`. Nothing else in the
binary path is touched.

**Data (unchanged).** `load_from_disk("datasets/scifact_labelprediction/data")`; binary subset
`{SUPPORT, CONTRADICT}` on train (957) and validation (338); `groups = text_1` (claim). Fit and
select on train only.

**Representation (fixed, I52/I54).** Frozen `all-MiniLM-L6-v2` via `AutoTokenizer`/`AutoModel`,
`local_files_only=True`, CPU, `eval()`/`no_grad()`, attention-mask mean-pool + L2-norm → 384-d;
per-pair feature `concat[u, v, |u−v|]` = 1152-d. No `u*v`, no TF-IDF, no scaler, no pooling change.

**Head + selection (unchanged rule, I20).** `LogisticRegression(class_weight="balanced",
random_state=42, solver="liblinear", max_iter≥2000)`, default 0.5 threshold. Select **only C**
over the extended grid by `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
grouped by claim, scoring mean macro-F1; deterministic tie-break `(-mean, std, C)`. Refit the
selected `C` on the full binary train, predict the 338 validation pairs **once**.

**3-way diagnostic (unchanged, I42).** Keep the existing TF-IDF + linear grouped-CV 3-way
pipeline exactly as-is; regenerate `predictions_threeway_val.jsonl` (expected identical to parent).
Un-gated; documented as a mixed-method diagnostic.

**Determinism / offline contract (unchanged).** Env pins, `torch.manual_seed(42)`,
`set_num_threads(1)`, fixed id-sorted encode order, pinned label ordering
(`BINARY_LABELS=["CONTRADICT","SUPPORT"]`). Assert exact id-set equality (338 / 3078) and legal
labels before writing; verify a repeat run is identically-scored.

**Guardrail (unchanged).** Runner self-checks that its own recomputed binary macro-F1
(predictions vs gold) matches `metrics.json` and beats the majority floor — a sanity assertion,
not a substitute for the sealed scorer. **Additional diagnostic (I55):** log the confusion matrix
of the CV-selected head so a near-constant / degenerate small-`C` operating point is visible in
`REPORT.md` rather than silently accepted.

---

## 5. Step-by-step execution plan (for the execution invocation)

1. **Edit one line** in `code/run_experiment.py`: extend `BINARY_C_GRID` to
   `(0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 5.0)`. Leave `select_binary_C`, the head, the encoder, and
   the 3-way path untouched. (No new install; MiniLM runtime already present, I45.)
2. **Run end-to-end** (`OMP_NUM_THREADS=1 python code/run_experiment.py`): grouped-CV over the
   extended grid, refit the selected `C`, predict the 338 binary + 3078 3-way validation pairs.
3. **Emit + self-validate:** write the four `results/` files; assert binary id-set == gold
   (338, no dup), 3-way == 3078, legal labels, self-report macro-F1 match, beats majority floor.
   Record the **full extended `binary_C_grid` CV records** and the selected `C` in
   `metrics.json`/`run_meta.json`.
4. **Determinism check:** repeat run → identically-scored predictions.
5. **Read the CV table + validation confusion matrix (I55).** If the winner is again the grid's
   smallest value (0.01) or the selected head is near-constant, record that as a boundary/degeneracy
   observation; **do not** adaptively re-extend the grid (out of scope, §1). Report honestly.
6. **Update `REPORT.md`** (extended C-grid CV table, new selected `C`, headline binary macro-F1
   vs the fixed-grid node 0.5022, per-class + confusion, error analysis, limitations incl. small
   binary set, no-held-out-test caveat, mixed-method 3-way note) and **`papers/scifact_baseline.tex`**
   consistently; recompile the paper.
7. **Update this plan's progress section** with the outcome (PASS / above-parent / below-target)
   and finish the phase.

---

## 6. Decision / evidence criteria (autonomous — C-level)

Proceed autonomously, logging a C-level idea, when a choice stays within the approved plan and
does not change research scope, evaluation meaning, or protected boundaries:

- **Final selected `C`** and the full extended-grid CV means/stds — log as an `experiment_result`
  (esp. whether the winner moved below 0.1 and whether validation macro-F1 rose above 0.5022).
- **Boundary / degeneracy observation** (I55): if `C=0.01` wins or the head is near-constant,
  log the honest observation; do not re-extend.
- **Report/paper framing** consistent with binary-primary / 3-way-secondary and an honest
  single-variable comparison against the fixed-grid node 0.5022.
- Trivial convergence-only adjustments (see §8) — log as `implementation_fact` only if they
  materially affect determinism or results.

**Evidence bar to declare success:** recomputed (own) binary macro-F1 vs gold; id-set equality
(338/3078) + legal labels verified; determinism verified by repeat run; and — for the headline —
where the recomputed macro-F1 sits relative to the parent 0.5022 and the majority (~0.390),
stratified (~0.500), and effective ~0.55 bars (I15). The **sealed scorer remains authoritative**;
the runner reports its own recompute.

---

## 7. Escalation criteria (manager / human feedback)

Escalate (raise, do not silently deviate) only when the worker cannot proceed within the approved
plan without changing intent:

- The single-variable change **cannot clear the beat-the-floor gate** after this one fixed run.
  Report the honest result (a clean single-variable comparison vs the fixed-grid node 0.5022, per
  the proposal's own "reported honestly without scope expansion" clause); do **not** expand scope
  (no `StandardScaler`, no `class_weight`/threshold search, no `u*v`, no operator search, no second
  encoder, no adaptive grid re-extension) to force a PASS. Whether to accept another below-target
  result or authorize further head-level exploration is a human-intent judgment (cf. I47/I51).
- Grouped-CV macro-F1 is **still rising at the new smallest `C` (0.01)** and the worker is tempted
  to chase the optimum lower — that would change the single-variable scope; stop and report the
  boundary result (I55), leaving any adaptive-grid or lower-floor decision to the human.
- Any temptation to **change the scored split, binary-primary framing, the gated metric, or
  fit/tune/threshold on validation** — forbidden; escalate.
- The **gold dataset appears corrupt/altered**, or the id set does not match the contract's
  expected 338/3078 coverage.
- Any need to **modify protected artifacts** (`datasets/`, sealed `scoring/`), install/download
  weights, or swap the model. (No new install is expected this attempt.)
- The MiniLM runtime unexpectedly fails to load offline or the run is **non-deterministic**
  across repeats — investigate; if unresolvable within scope, escalate.

Reintroducing latency/wall-clock as a scored/gated quantity is out of bounds (provenance logging
only).

---

## 8. Known risks, gaps, stop conditions

- **Risk: movement is modest / still below the ~0.55 bar.** The parent grid clustered tightly and
  the gap is −0.0479; a smaller `C` may raise validation macro-F1 only marginally, or CV-optimal
  regularization on **train** may not transfer to **validation**. Stop condition: report the honest
  single-variable result and escalate per §7 — do not expand scope.
- **Risk: degenerate small-`C` head.** Very strong regularization can collapse the head toward a
  near-constant balanced-prior predictor (validation macro-F1 → ~stratified/majority floor).
  Mitigation: the grouped-CV rule only selects it if it maximizes train grouped-CV macro-F1; the
  confusion-matrix diagnostic (I55) surfaces degeneracy in the report rather than hiding it.
- **Risk: adaptive-grid scope creep** (re-extending downward if 0.01 wins). Mitigation: one fixed
  bounded grid, pre-registered (I55); no mid-attempt re-extension.
- **Risk: non-determinism from the torch step.** Mitigation: unchanged from the reproducible parent
  run (single-thread, seeds, eval/no_grad, fixed encode order); repeat-run identically-scored check.
- **Risk: LogReg convergence warnings at small `C`.** liblinear at small `C` typically converges
  easily (stronger regularization → smoother objective); if a convergence warning appears, a
  minimal `max_iter` bump is a convergence-only, results-neutral adjustment (log as
  `implementation_fact`), not a searched hyperparameter.
- **Risk: id-set / label mismatch** fails the scorer. Mitigation: explicit assertions before
  writing (unchanged from parent).
- **Gap: no public test labels.** Validation is the scored split; documented as a limitation.
- **Gap: mixed-method diagnostic** (binary=MiniLM, 3-way=TF-IDF, I42). Documented explicitly;
  3-way is un-gated and expected unchanged from parent.
- **Stop condition:** do not proceed to report/paper writing until the binary predictions +
  metrics are produced and self-validated; do not adaptively re-extend the grid under any outcome.

---

## 9. Current progress

- **Planning: COMPLETE** for the approved single-variable C-grid extension (I52/I54).
  - Decision **I55** logged: pre-registered **fixed bounded** downward extension
    `BINARY_C_GRID=(0.01,0.02,0.05,0.1,0.5,1.0,5.0)`, unchanged grouped-CV selection rule, **no
    adaptive chasing**, and a confusion-matrix degeneracy diagnostic so a boundary/near-constant
    small-`C` win is reported honestly rather than worked around. Premises: I46 (monotone CV /
    boundary winner), I15 (floors / effective bar), I20 (grouped CV).
  - Single change localized to `code/run_experiment.py:112`; all other binary-path code, the
    encoder/representation, the 3-way TF-IDF path, and all protected boundaries held fixed.
  - No new install or feasibility gate needed (MiniLM runtime already present and deterministic,
    I45/I46).

- **Execution: COMPLETE** (human plan approval I57 received; single-variable C-grid extension executed).
  - **Code change applied (one line + I55 diagnostic):** `code/run_experiment.py:116`
    `BINARY_C_GRID = (0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 5.0)`. `select_binary_C` rule, encoder,
    representation, head family (`class_weight="balanced"`, default 0.5 threshold, no scaler),
    and the 3-way TF-IDF path are all unchanged. Added an I55 confusion-matrix degeneracy
    diagnostic (printed + written to `metrics.json`, provenance-only).
  - **Result (runner's own recompute; sealed scorer authoritative):** grouped-CV selected
    **C=0.02** — an **interior** optimum, NOT the new grid boundary. Extended-grid CV means:
    `{0.01:0.606, 0.02:0.608(peak), 0.05:0.593, 0.1:0.582, 0.5:0.508, 1.0:0.486, 5.0:0.449}`;
    the curve turns over at 0.01, so the pre-registered "no adaptive re-extension" rule (I55)
    is satisfied cleanly. Validation binary **macro-F1 = 0.5117** (up from the fixed-grid node
    0.5022; +0.0095), accuracy 0.5207; SUPPORT F1 0.578, CONTRADICT F1 0.445; predicted-label
    counts 170 CONTRADICT / 168 SUPPORT → **non-degenerate** (`is_constant_predictor=false`).
    3-way TF-IDF diagnostic unchanged (acc 0.848, macro-F1 0.383). **Outcome: above-parent,
    above both trivial floors (majority ~0.390, stratified ~0.500), but still below the
    effective ~0.55 pass bar.** Logged as C-level `experiment_result` **I58** (premises I46, I55, I15).
  - **Self-validation + determinism:** id-set equality (338 binary / 3078 3-way), legal labels,
    self-report macro-F1 match, beats majority floor — all OK. Two independent full runs produced
    **byte-identical** binary and 3-way prediction files and an identical recomputed macro-F1.
  - **Artifacts regenerated/updated:** `results/predictions_binary_val.jsonl` (338),
    `results/predictions_threeway_val.jsonl` (3078), `results/metrics.json` (extended C-grid +
    confusion matrix), `results/run_meta.json`; `REPORT.md` and `papers/scifact_baseline.tex`
    reframed around the single-variable C-grid extension (extended CV table, per-class, confusion,
    error analysis, limitations) and the paper recompiled cleanly (no undefined refs/citations).

- **Terminal state of this invocation:** execution complete; all scorer-required artifacts present
  and interface-conformant; determinism verified; report + paper updated; I58 logged; ready for
  phase finish review.
