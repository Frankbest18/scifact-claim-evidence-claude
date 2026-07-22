# Experiment Runner Plan — SciFact Claim/Evidence Classification

Living control artifact for the `experiment_runner` stage. **This revision plans the
approved AutoResearch representation-change attempt** off the root node (7c9ae23): replace
the TF-IDF binary features with a single fixed frozen-embedding claim/evidence interaction
representation, keeping the task, split, selection method, and gate unchanged. Written in
**plan mode**; no stage execution or public deliverables are produced in this invocation.
The only write in this planning invocation is this file.

Approved proposal: I39 → manager-legal I40 → **human-approved I41** (representation
`[u ; v ; |u-v|]`, 1152-d, MiniLM, `u*v` block explicitly removed).

Related HITL ideas (via `hitl-view-ideas`): floor math and effective gate **I15**
(majority ~0.39, stratified ~0.50, effective PASS bar ~0.55); grouped-CV leakage fix
**I20**; frozen-embedding direction **I24**; runner-venv lacks a transformer runtime
**I28**; MiniLM cached + offline load path + `sentence_transformers` wrapper broken
**I32**; human approval **I41**; parent honest-negative acceptance **I21**. Planning
decision **I42** (3-way diagnostic stays TF-IDF; MiniLM change scoped to the gated binary
task) is introduced here.

---

## 1. Goal and scope for this stage

**Goal.** Execute the human-approved single-variable representation change: swap the binary
task's TF-IDF features for a **frozen `all-MiniLM-L6-v2` `[u ; v ; |u-v|]` interaction
representation (1152-d)**, feed it to the same scikit-learn LogisticRegression head selected
by train-only StratifiedGroupKFold-by-claim, and regenerate all scorer-required artifacts
deterministically and offline. Measure whether this moves the gated
`binary_macro_f1_above_floor` above the parent's −0.087, ideally above the +0.05 target.

**In scope (execution invocation, not this one):**
- One-time CPU-only inference-runtime install into the isolated `.venv`
  (`sentence-transformers` + CPU-only `torch`), permitted by I41 **solely** to run the
  already-cached encoder weights.
- Modify `code/run_experiment.py`: add an offline MiniLM feature extractor and replace the
  **binary** design matrix with the fixed 1152-d interaction vector; keep the grouped-CV
  LogReg head, refit-once-predict-once flow, and all determinism/id-set/label assertions.
- Regenerate `results/predictions_binary_val.jsonl` (gated), `results/metrics.json`,
  `results/predictions_threeway_val.jsonl`, `results/run_meta.json`.
- Update `REPORT.md` and `papers/scifact_baseline.tex` to the new method + results.
- `code/<entrypoint>.py` wrapper stays unchanged (delegates to `run_experiment.py`).

**Out of scope / forbidden (per I41 "keep fixed" + prior guardrails):**
- Any weight download; any other model; any method substitution. If the CPU-only inference
  runtime cannot be installed, **report infeasibility** rather than substituting (I41 §6).
- Changing the task, scored split (validation), binary-primary framing, or the gated metric
  `binary_macro_f1_above_floor`; fitting/tuning on validation.
- Adding TF-IDF features, `u*v`, or lexical/directional-cue branches to the binary matrix;
  searching/ablating over interaction operators (representation is FIXED, only head C is
  selected).
- Modifying anything under `datasets/`; reading/editing sealed scorer internals
  (`scoring/eval.py`, `scoring/targets.json`, `scoring/results.json`); GPU; paid API; any
  network at run time.
- Re-running resource finding; modifying `scoring/interface.md`.

---

## 2. Current workspace state and assumptions

**Verified during planning (read-only reconnaissance):**
- `code/run_experiment.py` (parent) is the deterministic TF-IDF + grouped-CV runner:
  `set_seed(42)`, single-thread env pins (lines 40–46, incl. `HF_HUB_OFFLINE=1`/
  `TRANSFORMERS_OFFLINE=1` already set), `build_view()` already emits per-row `text_1`
  (claim), `text_2` (evidence), and `groups=text_1` for grouped CV. Binary view = 957 train
  / 338 val; 3-way = 8358 train / 3078 val. Emission + self-validation asserts (id-set
  equality, legal labels, self-report macro-F1 match, beats-majority-floor) are in place.
- `code/<entrypoint>.py` is the thin `runpy` wrapper delegating to `run_experiment.py`
  (satisfies the literal `path.exists()` contract; keep unchanged).
- `results/` holds the parent's emitted artifacts (binary 338, 3-way 3078, metrics,
  run_meta). These will be overwritten by the new deterministic run.
- Runner `.venv` = Python 3.12.13 with sklearn 1.9.0 / numpy 2.5.1 / scipy / pandas /
  datasets 5.0.0 / huggingface_hub — **no torch/transformers** (I28).
- MiniLM (`sentence-transformers/all-MiniLM-L6-v2`) is complete in the local HF cache and
  loads offline via `transformers` `AutoTokenizer`/`AutoModel` with `local_files_only=True`;
  the `sentence_transformers` wrapper is **broken** here (`ImportError: cannot import name
  'Dataset' from 'datasets'`), so load via `transformers` directly and mean-pool manually
  (I32).
- `scoring/interface.md` matches the protocol in the stage prompt. Sealed scorer files were
  **not** opened.

**Assumptions:**
- The one-time CPU-only install (`torch` CPU + `sentence-transformers` or just
  `transformers`) succeeds in the isolated `.venv`; weights are already local so no download
  occurs. If it fails → infeasibility escalation (§7), not substitution.
- MiniLM CPU forward in `eval()`/`no_grad()`, single-thread, float32, is deterministic (no
  dropout at inference; embeddings are a pure function of input text) → byte-identical-scored
  regeneration holds across runs.
- The scorer inner-joins on `id` and recomputes all metrics; the runner must emit the exact
  gold binary id set (338) and full 3-way id set (3078) — no missing/extra/duplicate.
- Encoding ~1.3k binary texts (+ dedup) on CPU is well within the 7200 s budget; the 3-way
  TF-IDF path is unchanged and fast (parent full run ≈ 271 s).

---

## 3. Intended artifacts to create or update

| Path | Required by scorer | Action |
|---|---|---|
| `code/run_experiment.py` | yes | **Modify**: add offline MiniLM extractor + fixed 1152-d `[u;v;|u-v|]` binary representation + grouped-CV LogReg (select C only). 3-way path unchanged (I42). |
| `code/<entrypoint>.py` | yes | Unchanged (delegating wrapper). |
| `results/predictions_binary_val.jsonl` | yes | **Regenerate** — 338 `{id,pred}` over gold binary subset; drives the gate. |
| `results/metrics.json` | yes | **Regenerate** — binary accuracy/macro-F1/per-class + 3-way + seed + versions + `model` (encoder id, interaction, LogReg C). Provenance/integrity cross-check only. |
| `results/predictions_threeway_val.jsonl` | optional | **Regenerate** — 3078 `{id,pred}` from the unchanged TF-IDF 3-way head (I42). |
| `results/run_meta.json` | optional | **Regenerate** — seed, CPU-only, offline flags, encoder id + snapshot, added inference-runtime versions, entrypoint pointer. |
| `REPORT.md` | (idea output) | **Update** — new method, binary results, per-class + confusion, error analysis, limitations; single-variable comparison vs parent 0.413. |
| `papers/scifact_baseline.tex` (+ `references.bib`) | (idea output) | **Update** — consistent with the report. |

All prediction/metric writes are `results/`-scoped. No `datasets/` writes.

---

## 4. Method design (what the modified runner will do)

**Data (unchanged).** `load_from_disk("datasets/scifact_labelprediction/data")`; `build_view`
binary subset `{SUPPORT, CONTRADICT}` on train (957) and validation (338), with
`groups = text_1` (claim). Fit/select on train only.

**Encoder (fixed, offline, I32).** Load `all-MiniLM-L6-v2` once via
`AutoTokenizer`/`AutoModel` with `local_files_only=True`, CPU, `model.eval()`. Set
`torch.manual_seed(42)`, `torch.set_num_threads(1)`. For a batch of texts: tokenize, run
under `torch.no_grad()`, **attention-mask mean-pool** the last hidden state, then
**L2-normalize** → 384-d vectors. Encode `text_1` → u, `text_2` → v **independently**, in a
**fixed id-sorted order**. (Cache by unique text to avoid recompute; result identical.)

**Binary representation (FIXED, no search — I41).** Per pair, feature =
`concat[ u , v , |u − v| ]` = 1152-d. No `u*v`; no TF-IDF; no lexical branches. Fed directly
to the linear head (embeddings already L2-normalized; no additional scaler, to keep the
representation exactly as approved).

**Head + selection (unchanged, I20 preserved).** `LogisticRegression(class_weight="balanced",
random_state=42, solver="liblinear", max_iter≥2000)`. Select **only C** (bounded grid, e.g.
{0.1, 0.5, 1.0, 5.0}) by **StratifiedGroupKFold(n_splits=5) grouped by claim text** on train
only, scoring mean macro-F1. Deterministic tie-break (max mean → min std → name). Refit the
selected C on the full binary train, predict the 338 validation pairs **once**.

**3-way diagnostic (unchanged — decision I42).** Keep the existing TF-IDF + linear grouped-CV
3-way pipeline exactly as-is; regenerate `predictions_threeway_val.jsonl` from it. Un-gated;
documented in the report as a mixed-method diagnostic (binary=MiniLM, 3-way=TF-IDF). This
keeps the approved change strictly on the gated binary task and avoids encoding 8358 extra
train pairs.

**Determinism / offline contract.** Keep the parent's env pins; add
`torch.manual_seed(42)` + `torch.set_num_threads(1)` + `use_deterministic_algorithms` if
available; encode in fixed id-sorted order; pinned label ordering
(`BINARY_LABELS=["CONTRADICT","SUPPORT"]`). Assert exact id-set equality (338 / 3078) and
legal labels before writing. Verify a repeat run is identically-scored.

**Guardrail (unchanged).** Runner self-checks that its own recomputed binary macro-F1
(predictions vs gold) matches `metrics.json` and beats the majority floor — a sanity
assertion, not a substitute for the sealed scorer.

---

## 5. Step-by-step execution plan (for the execution invocation)

1. **Feasibility gate (pre-flight, blocking).** Install CPU-only `torch` + inference runtime
   into `.venv` (I41 §6). Smoke-test: load MiniLM offline (`local_files_only=True`) via
   `transformers`, encode 2 sample texts, confirm 384-d output. **If install or offline load
   fails → STOP and escalate infeasibility (§7); do not substitute.** Record installed
   versions.
2. **Add the encoder module** to `code/run_experiment.py`: offline load, attention-mask mean
   pooling, L2-normalize, id-sorted deterministic encode with a per-text cache.
3. **Replace the binary design matrix** with `concat[u, v, |u−v|]` (1152-d). Keep
   `build_view`, grouped-CV structure, and the refit-once/predict-once flow. Reduce the
   binary grid to **C-only** over the LogReg head (encoder + interaction fixed).
4. **Leave the 3-way path unchanged** (TF-IDF grouped-CV; I42).
5. **Run end-to-end** (`OMP_NUM_THREADS=1 python code/run_experiment.py`): select C by
   train-only grouped CV, refit, predict the 338 binary + 3078 3-way validation pairs.
6. **Emit + self-validate:** write the four `results/` files; assert binary id-set == gold
   (338, no dup), 3-way == 3078, legal labels, self-report macro-F1 match, beats majority
   floor. Record encoder id + offline provenance + added-runtime versions in
   `run_meta.json`/`metrics.json`.
7. **Determinism check:** repeat run → identically-scored predictions.
8. **Update `REPORT.md`** (method change, headline binary macro-F1, per-class + confusion,
   directional/antonymic error analysis vs parent, limitations incl. small binary set,
   NOINFO imbalance, no-held-out-test caveat, mixed-method 3-way note) and
   **`papers/scifact_baseline.tex`** consistently.
9. **Update this plan's progress section** with the outcome (PASS / above-floor / still
   below-floor) and finish the phase.

---

## 6. Decision / evidence criteria (autonomous — C-level)

Proceed autonomously, logging a C-level idea, when a choice stays within the approved plan
and does not change research scope, evaluation meaning, or protected boundaries:

- **Final LogReg C** from the bounded grid via train-only grouped CV — log the winner + CV
  macro-F1 as an `experiment_result`.
- **Encoding implementation details** that do not change the fixed representation: batch
  size, tokenizer `max_length`/truncation, per-text caching, dtype — log as
  `implement­ation_fact` only if they materially affect results or determinism.
- **3-way head configuration** (unchanged TF-IDF; diagnostic only) — per I42.
- **Installed inference-runtime versions** actually used — record for provenance; log if a
  version constraint forces a deviation.
- **Report/paper framing** consistent with binary-primary / 3-way-secondary and an honest
  single-variable comparison against the parent's 0.413.

Evidence bar to declare success: recomputed (own) binary macro-F1 vs gold, id-set equality
(338/3078) + legal labels verified, determinism verified by repeat run, and — for the
headline — where the recomputed macro-F1 sits relative to the majority (~0.39), stratified
(~0.50), and effective ~0.55 bars (I15). The **sealed scorer remains authoritative**; the
runner reports its own recompute.

---

## 7. Escalation criteria (manager / human feedback)

Escalate (raise, do not silently deviate) only when the worker cannot proceed within the
approved plan without changing intent:

- **Inference-runtime install or offline encoder load is infeasible** in `.venv` (I28/I32).
  Per I41 §6, report infeasibility rather than substituting a different model/method — this
  is a hard stop that determines whether the attempt can run at all.
- The approved change **cannot clear the beat-the-floor gate** after this single fixed run.
  Report the honest result (a clean single-variable comparison vs the parent 0.413, per the
  proposal's own "even if it does not clear the bar" clause); do **not** expand scope
  (no `u*v`, no operator search, no second encoder, no transformer fine-tuning) to force a
  PASS. Whether to accept another below-floor negative or authorize further exploration is a
  human-intent judgment (cf. the parent's I21 O1 acceptance).
- Any temptation to **change the scored split, binary-primary framing, the gated metric, or
  fit/tune on validation** — forbidden; escalate.
- The **gold dataset appears corrupt/altered**, or the id set does not match the contract's
  expected 338/3078 coverage.
- Any need to **modify protected artifacts** (`datasets/`, sealed `scoring/`) or to
  **download weights / swap the model**.

Reintroducing latency/wall-clock as a scored/gated quantity is out of bounds (provenance
logging only).

---

## 8. Known risks, gaps, stop conditions

- **Risk: inference-runtime install fails** (no torch/transformers in `.venv`, I28).
  Mitigation: pre-flight feasibility gate (§5.1); infeasibility escalation, no substitution.
- **Risk: non-determinism from the added torch step** (threading, BLAS). Mitigation:
  single-thread, `torch.manual_seed(42)`, eval/no_grad, fixed id-sorted encode order,
  deterministic algorithms; repeat-run identically-scored check.
- **Risk: representational change still below the ~0.55 bar.** The parent's bag-of-words
  ceiling was representational (I21); MiniLM adds contextual meaning, but a 1152-d frozen
  representation on 957 train pairs may still fall short. Stop condition: report the honest
  result and escalate per §7 — do not expand scope.
- **Risk: id-set / label mismatch** fails the scorer. Mitigation: explicit assertions before
  writing (unchanged from parent).
- **Risk: scope creep** (adding `u*v`, TF-IDF, or operator search). Mitigation: representation
  is FIXED; only C is selected (I41).
- **Gap: no public test labels.** Validation is the scored split; documented as a limitation.
- **Gap: mixed-method diagnostic** (binary=MiniLM, 3-way=TF-IDF, I42). Documented explicitly;
  3-way is un-gated.
- **Stop condition:** do not proceed to report/paper writing until the binary predictions +
  metrics are produced and self-validated; do not proceed at all if the feasibility gate
  fails (escalate).

---

## 9. Current progress

- **Planning: COMPLETE** for the approved frozen-embedding attempt (I41).
  - Decision **I42** logged (3-way stays TF-IDF; MiniLM change confined to the gated
    binary artifact), citing I41/I24/I15.

- **Execution: COMPLETE.** All approved plan steps (§5.1–§5.9) done.
  - **Feasibility gate PASSED (I45).** One-time CPU-only install into `.venv` succeeded:
    **torch 2.13.0 + transformers 5.14.1** (macOS arm64, Py 3.12.13). MiniLM loads fully
    offline (`local_files_only=True`, `HF_HUB_OFFLINE=1`) via `transformers`
    AutoTokenizer/AutoModel; mean-pool + L2-norm yields 384-d unit vectors; two encodes
    gave max-abs-diff 0.0. No weight download; no infeasibility escalation needed.
  - **Code modified** (`code/run_experiment.py`): added the offline MiniLM extractor
    (attention-mask mean pooling, L2-normalize, id-sorted deterministic encode with a
    per-text cache, `torch.manual_seed(42)`, `set_num_threads(1)`, eval/no_grad); replaced
    the **binary** design matrix with the fixed 1152-d `[u ; v ; |u-v|]` interaction;
    binary head selects **only C** via train-only StratifiedGroupKFold-by-claim (I20).
    3-way path left as TF-IDF (I42). `code/<entrypoint>.py` wrapper unchanged.
  - **Ran end-to-end** deterministically (offline, single-thread, seed=42, ~225 s CPU).
    Emitted + self-validated all four `results/` artifacts: `predictions_binary_val.jsonl`
    (338 == gold binary subset, no dup/extra/missing), `predictions_threeway_val.jsonl`
    (3078), `metrics.json` (+ encoder provenance and full C-grid), `run_meta.json`
    (torch/transformers versions, encoder id, offline flags). id-set equality, legal
    labels, self-report macro-F1 match, and beats-majority-floor checks all pass.
    **Determinism verified:** a repeat run produced **byte-identical** binary and 3-way
    prediction files.
  - **Headline result (I46; runner's own recompute, sealed scorer authoritative):**
    binary SUPPORT-vs-CONTRADICT macro-F1 = **0.5022** (parent 0.413), accuracy 0.512;
    SUPPORT F1 0.571, **CONTRADICT F1 0.291 → 0.433** (recall 0.320 → 0.516; the predicted
    gain). Selected **C=0.1** (grouped-CV macro-F1 0.582 ± 0.047). Vs the floors (majority
    ~0.390, stratified ~0.500; I15): the result now **beats the majority floor and reaches
    the stratified floor**, so `binary_macro_f1_above_floor` moves from **−0.087 to ≈ +0.002**
    — a large single-variable improvement that crosses above the stratified floor for the
    first time, but still **below the +0.05 pass target** (effective bar ~0.55). 3-way
    diagnostic (unchanged TF-IDF): acc 0.848, macro-F1 0.383.
  - **Finalization stance (in-scope, no raise):** per §7, escalation is required only when
    the worker cannot proceed within the approved plan without changing intent. The proposal
    (I41) explicitly pre-accepted a below-bar result as "a clean single-variable comparison,"
    and the approved artifacts include the report/paper updates — so finalizing honestly is
    **within** the approved plan. No scope was expanded (no `u*v`, no operator search, no
    second encoder, no fine-tuning, no split/framing/metric change, no fitting on validation).
    The improved-but-still-below-floor outcome is surfaced to the manager/human at the
    finish-review checkpoint (the frontier decision), consistent with the parent's I21 path.
  - **Deliverables updated:** `REPORT.md` (new method, single-variable comparison vs 0.413,
    per-class + confusion, "why embeddings help / where it stops", mixed-method 3-way note,
    limitations) and `papers/scifact_baseline.tex` (rewritten to the frozen-embedding method
    and results; **compiles cleanly**, pdflatex+bibtex, no undefined references).

- **Terminal state:** every scorer-required artifact exists and self-validates; no work left
  running; plan progress current. Ready for finish review.
