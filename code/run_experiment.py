#!/usr/bin/env python
"""
SciFact claim/evidence classification — CPU-only, deterministic baseline.

This is the single entrypoint for the experiment_runner stage. It:

  1. Loads the read-only gold dataset from datasets/scifact_labelprediction/data.
  2. Builds the binary SUPPORT-vs-CONTRADICT view (primary task) and the full
     3-way view (secondary diagnostic).
  3. PRIMARY (binary, gated) representation: a FIXED frozen sentence-embedding
     claim/evidence interaction. The claim (text_1 -> u) and the evidence
     (text_2 -> v) are each encoded INDEPENDENTLY with the frozen, offline-loaded
     `sentence-transformers/all-MiniLM-L6-v2` encoder (attention-mask mean pooling
     over the last hidden state, then L2-normalized 384-d vectors); the per-pair
     feature is the single concatenation [u ; v ; |u - v|] (1152-d). This one
     construction is NEVER searched/ablated. Only the linear head's C is selected,
     by stratified GROUP k-fold cross-validation on the TRAIN split ONLY (grouped
     by claim text; never touching validation).
  4. SECONDARY (3-way, un-gated diagnostic) representation is UNCHANGED: a TF-IDF +
     linear pipeline selected by the same train-only grouped CV. Keeping the
     frozen-embedding change scoped to the gated binary task (decision I42).
  5. Refits the winning binary head on the full binary train split and predicts the
     validation binary subset once; refits the 3-way pipeline on full train and
     predicts all validation pairs once.
  6. Emits the scorer-required artifacts under results/:
       - results/predictions_binary_val.jsonl   (required; drives the gate)
       - results/metrics.json                    (required; provenance + cross-check)
       - results/predictions_threeway_val.jsonl  (optional; 3-way diagnostic)
       - results/run_meta.json                   (optional; provenance)
  7. Self-validates: reloads emitted files, asserts exact id-set equality against
     the gold id sets, legal labels, and that binary macro-F1 beats the majority floor.

Contract compliance (scoring/interface.md):
  - Fit on train only; predict on validation. No fitting/tuning on validation.
    The frozen encoder is a fixed feature extractor (eval mode, no gradient updates,
    no fine-tuning); encoding validation text is feature extraction, not fitting.
  - Emit exactly one {"id","pred"} per gold validation binary-subset pair (338),
    id set == gold binary id set exactly (no missing/extra/dup).
  - 3-way file covers all validation pairs (3078) with legal labels.
  - Deterministic: fixed seeds, single-threaded, fixed id-sorted encode order.
  - No writes under datasets/. No network access at run time: the encoder is loaded
    strictly offline from the local HF cache (local_files_only=True, HF_HUB_OFFLINE=1,
    TRANSFORMERS_OFFLINE=1). No weight download occurs.

Reproduce (requires the one-time CPU-only inference runtime: torch + transformers):
    OMP_NUM_THREADS=1 python code/run_experiment.py
"""

from __future__ import annotations

# --- Force single-threaded BLAS/OpenMP BEFORE importing numpy/sklearn, for determinism ---
import os

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from datasets import load_from_disk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
SEED = 42
N_FOLDS = 5

# Paths (workspace-relative; resolved from this file's location so the script is
# runnable from any working directory).
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "scifact_labelprediction" / "data"
RESULTS_DIR = ROOT / "results"

# Label spaces (pinned ordering).
BINARY_LABELS = ["CONTRADICT", "SUPPORT"]
THREEWAY_LABELS = ["CONTRADICT", "NOINFO", "SUPPORT"]

SEP = " [SEP] "

# --- Frozen sentence encoder (binary representation) ---------------------------------
# Exactly one encoder, already present complete in the local HF cache; loaded strictly
# offline. The sentence_transformers wrapper is broken in this environment (ImportError
# from `datasets`), so we load via transformers AutoTokenizer/AutoModel directly and
# mean-pool manually (idea I32).
ENCODER_ID = "sentence-transformers/all-MiniLM-L6-v2"
ENCODE_MAX_LEN = 256          # claim/evidence are single sentences; 256 tokens is ample
ENCODE_BATCH = 32             # fixed batch size -> deterministic batching across runs
# Bounded regularization grid for the linear head (ONLY thing selected; representation
# and encoder are fixed). Pre-registered FIXED downward extension below the prior winner
# 0.1 (idea I55): the parent grouped-CV macro-F1 rose monotonically as C shrank
# (0.582/0.508/0.486/0.449, winner at the 0.1 boundary), so the optimum may lie below 0.1.
# No adaptive re-extension within this attempt; the unchanged grouped-CV rule selects C.
BINARY_C_GRID = (0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 5.0)

# Lazily-initialized encoder state (torch module, tokenizer, model).
_ENC = {}


def set_seed(seed: int = SEED) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


# --------------------------------------------------------------------------------------
# Frozen encoder: offline load + deterministic mean-pooled embeddings
# --------------------------------------------------------------------------------------
def load_encoder():
    """Load the frozen MiniLM encoder once, strictly offline, on CPU in eval mode.

    Uses transformers AutoTokenizer/AutoModel with local_files_only=True (NOT the broken
    sentence_transformers wrapper; idea I32). Pins torch to a single thread and a fixed
    seed. No weight download occurs — weights are already in the local HF cache.
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(ENCODER_ID, local_files_only=True)
    model = AutoModel.from_pretrained(ENCODER_ID, local_files_only=True)
    model.eval()
    _ENC["torch"] = torch
    _ENC["tok"] = tok
    _ENC["model"] = model
    # Resolve the concrete snapshot dir for provenance (best-effort).
    _ENC["snapshot"] = getattr(model.config, "_name_or_path", ENCODER_ID)
    import transformers
    _ENC["torch_version"] = torch.__version__
    _ENC["transformers_version"] = transformers.__version__


def encode_unique(texts):
    """Return {text: np.ndarray(384,)} for the UNIQUE texts.

    Deterministic: unique texts are encoded in a FIXED sorted order with a fixed batch
    size, under torch.no_grad() in eval mode; attention-mask mean pooling over the last
    hidden state followed by L2 normalization. Padding does not affect real-token
    embeddings (masked in both attention and pooling), so results are batching-stable.
    """
    torch = _ENC["torch"]
    tok = _ENC["tok"]
    model = _ENC["model"]
    uniq = sorted(set(texts))
    out_map = {}
    for i in range(0, len(uniq), ENCODE_BATCH):
        batch = uniq[i:i + ENCODE_BATCH]
        enc = tok(batch, padding=True, truncation=True, max_length=ENCODE_MAX_LEN,
                  return_tensors="pt")
        with torch.no_grad():
            hidden = model(**enc).last_hidden_state          # (B, T, 384)
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)  # (B, T, 1)
        summed = (hidden * mask).sum(dim=1)                  # (B, 384)
        counts = mask.sum(dim=1).clamp(min=1e-9)             # (B, 1)
        emb = summed / counts
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        emb = emb.numpy().astype(np.float64)
        for t, e in zip(batch, emb):
            out_map[t] = e
    return out_map


def pair_features(rows, emb_map):
    """Build the fixed 1152-d interaction matrix [u ; v ; |u - v|] for the given rows.

    u = claim (text_1) embedding, v = evidence (text_2) embedding.
    """
    feats = np.empty((len(rows), 3 * 384), dtype=np.float64)
    for i, r in enumerate(rows):
        u = emb_map[r["text_1"] or ""]
        v = emb_map[r["text_2"] or ""]
        feats[i, :384] = u
        feats[i, 384:768] = v
        feats[i, 768:] = np.abs(u - v)
    return feats


# --------------------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------------------
def make_text(row: dict, mode: str) -> str:
    """Construct the input text field for a row.

    mode = 'claim_evidence' -> claim [SEP] evidence  (default, uses both fields)
    mode = 'evidence_only'  -> evidence sentence only
    """
    claim = row["text_1"] or ""
    evidence = row["text_2"] or ""
    if mode == "evidence_only":
        return evidence
    return claim + SEP + evidence


def build_view(dataset, labels_keep):
    """Return (ids, rows, labels, groups) for rows whose gold label is in
    labels_keep, preserving dataset order.

    rows is a list of dicts with text_1/text_2. groups is the claim text
    (text_1) used as the grouping key for grouped cross-validation: in SciFact a
    single claim yields several claim/evidence pairs that share the claim text and
    label, so leaving whole claims out during CV (rather than random pairs) makes
    the CV estimate reflect generalization to UNSEEN claims — the same condition
    the held-out validation split measures.
    """
    ids, rows, labels, groups = [], [], [], []
    for r in dataset:
        if r["label"] in labels_keep:
            ids.append(r["id"])
            rows.append({"text_1": r["text_1"], "text_2": r["text_2"]})
            labels.append(r["label"])
            groups.append(r["text_1"])
    return ids, rows, labels, groups


# --------------------------------------------------------------------------------------
# Candidate model grid
# --------------------------------------------------------------------------------------
def _tfidf(analyzer, ngram_range):
    return TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=2,
        lowercase=True,
        strip_accents="unicode",
    )


def make_pipeline(text_mode: str, vec_kind: str, clf_kind: str, C: float,
                  class_weight="balanced", n_classes: int = 2) -> Pipeline:
    """Build a TF-IDF + linear-classifier pipeline for a candidate config.

    The text_mode is handled outside the pipeline (at feature-string construction),
    so the pipeline itself just vectorizes + classifies.

    vec_kind:
      'word12'     -> word 1-2 grams
      'char25'     -> char word-boundary 2-5 grams (subword / morphology)
      'union'      -> FeatureUnion of word 1-2 grams + char_wb 2-4 grams
    class_weight: 'balanced' or None (natural priors); ignored by ComplementNB.
    n_classes selects a deterministic LogisticRegression solver (liblinear for
    binary; lbfgs for the 3-way multinomial task, since liblinear does not
    support multiclass).
    """
    if vec_kind == "word12":
        vectorizer = _tfidf("word", (1, 2))
    elif vec_kind == "char25":
        vectorizer = _tfidf("char_wb", (2, 5))
    elif vec_kind == "union":
        # Combine surface words with subword char n-grams: words capture lexical
        # cues (e.g. "increase"/"decrease", negations), char n-grams add robustness
        # to morphology and rare scientific tokens.
        vectorizer = FeatureUnion([
            ("word", _tfidf("word", (1, 2))),
            ("char", _tfidf("char_wb", (2, 4))),
        ])
    else:
        raise ValueError(f"unknown vec_kind {vec_kind}")

    if clf_kind == "logreg":
        solver = "liblinear" if n_classes == 2 else "lbfgs"
        clf = LogisticRegression(
            C=C,
            class_weight=class_weight,
            max_iter=2000,
            solver=solver,  # liblinear (binary) / lbfgs (multiclass); both deterministic
            random_state=SEED,
        )
    elif clf_kind == "linearsvc":
        clf = LinearSVC(
            C=C,
            class_weight=class_weight,
            random_state=SEED,
            max_iter=5000,
        )
    elif clf_kind == "complementnb":
        clf = ComplementNB(alpha=C)  # reuse C slot as alpha for NB
    else:
        raise ValueError(f"unknown clf_kind {clf_kind}")

    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def candidate_grid(rich: bool):
    """Yield candidate (name, text_mode, vec_kind, clf_kind, C, class_weight) tuples.

    rich=True  -> full bounded grid used for the primary (gated) binary task:
                  adds the word+char union vectorizer and natural-prior (None)
                  variants alongside 'balanced'.
    rich=False -> leaner grid for the secondary 3-way diagnostic (large train set),
                  to keep runtime modest; the 3-way selection does not affect the gate.
    """
    text_modes = ["claim_evidence", "evidence_only"]
    if rich:
        vec_kinds = ["word12", "char25", "union"]
        class_weights = ["balanced", None]
    else:
        vec_kinds = ["word12", "char25"]
        class_weights = ["balanced"]

    cw_tag = {"balanced": "bal", None: "nat"}
    for text_mode in text_modes:
        for vec_kind in vec_kinds:
            for cw in class_weights:
                for C in (0.5, 1.0, 5.0):
                    tag = f"{text_mode}|{vec_kind}|C{C}|{cw_tag[cw]}"
                    yield (f"logreg|{tag}", text_mode, vec_kind, "logreg", C, cw)
                    yield (f"svc|{tag}", text_mode, vec_kind, "linearsvc", C, cw)
            for alpha in (0.3, 1.0):
                # ComplementNB ignores class_weight; emit once per (text,vec).
                yield (f"cnb|{text_mode}|{vec_kind}|a{alpha}", text_mode, vec_kind,
                       "complementnb", alpha, None)


# --------------------------------------------------------------------------------------
# Cross-validated model selection (TRAIN ONLY)
# --------------------------------------------------------------------------------------
def cv_macro_f1(text_mode, vec_kind, clf_kind, C, class_weight, rows, y, groups, labels_order):
    """Mean macro-F1 over stratified GROUP k-fold CV on the given train rows.

    Grouping by claim text keeps all pairs of one claim in the same fold, so the
    CV estimate reflects generalization to unseen claims. Fits fresh pipelines
    inside each fold; the validation split is never involved.
    """
    X = np.array([make_text(r, text_mode) for r in rows], dtype=object)
    y_arr = np.array(y)
    groups_arr = np.array(groups)
    n_classes = len(labels_order)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    scores = []
    for tr_idx, va_idx in sgkf.split(X, y_arr, groups_arr):
        pipe = make_pipeline(text_mode, vec_kind, clf_kind, C, class_weight=class_weight,
                             n_classes=n_classes)
        pipe.fit(X[tr_idx].tolist(), y_arr[tr_idx])
        pred = pipe.predict(X[va_idx].tolist())
        scores.append(f1_score(y_arr[va_idx], pred, labels=labels_order, average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def select_model(rows, y, groups, labels_order, task_name, rich):
    """Run grouped CV over the candidate grid; return best config record and all records."""
    records = []
    for name, text_mode, vec_kind, clf_kind, C, class_weight in candidate_grid(rich):
        mean_f1, std_f1 = cv_macro_f1(text_mode, vec_kind, clf_kind, C, class_weight,
                                      rows, y, groups, labels_order)
        records.append(
            {
                "name": name,
                "text_mode": text_mode,
                "vec_kind": vec_kind,
                "clf_kind": clf_kind,
                "C": C,
                "class_weight": class_weight,
                "cv_macro_f1_mean": mean_f1,
                "cv_macro_f1_std": std_f1,
            }
        )
        print(f"  [{task_name}] {name:<38} CV macro-F1 = {mean_f1:.4f} ± {std_f1:.4f}")
    # Deterministic tie-break: highest mean, then lowest std, then name.
    records.sort(key=lambda r: (-r["cv_macro_f1_mean"], r["cv_macro_f1_std"], r["name"]))
    best = records[0]
    print(f"  [{task_name}] BEST -> {best['name']}  (CV macro-F1 {best['cv_macro_f1_mean']:.4f})")
    return best, records


# --------------------------------------------------------------------------------------
# Binary head selection on frozen-embedding features (TRAIN ONLY, grouped by claim)
# --------------------------------------------------------------------------------------
def make_binary_head(C: float) -> LogisticRegression:
    """The binary linear head: LogisticRegression, balanced, deterministic liblinear."""
    return LogisticRegression(
        C=C,
        class_weight="balanced",
        solver="liblinear",   # deterministic; well-suited to binary dense features
        max_iter=2000,
        random_state=SEED,
    )


def select_binary_C(X, y, groups, C_grid, labels_order):
    """Select ONLY the head's regularization C by stratified GROUP k-fold CV on TRAIN.

    Grouping by claim text keeps all pairs of one claim in the same fold, so the CV
    estimate reflects generalization to unseen claims (idea I20). The encoder, pooling,
    normalization, and the [u;v;|u-v|] interaction are all FIXED — never part of the
    search. Validation is never involved.
    """
    y_arr = np.array(y)
    groups_arr = np.array(groups)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    records = []
    for C in C_grid:
        scores = []
        for tr_idx, va_idx in sgkf.split(X, y_arr, groups_arr):
            clf = make_binary_head(C)
            clf.fit(X[tr_idx], y_arr[tr_idx])
            pred = clf.predict(X[va_idx])
            scores.append(f1_score(y_arr[va_idx], pred, labels=labels_order,
                                   average="macro", zero_division=0))
        rec = {
            "C": C,
            "cv_macro_f1_mean": float(np.mean(scores)),
            "cv_macro_f1_std": float(np.std(scores)),
        }
        records.append(rec)
        print(f"  [binary] C={C:<5} CV macro-F1 = {rec['cv_macro_f1_mean']:.4f} "
              f"± {rec['cv_macro_f1_std']:.4f}")
    # Deterministic tie-break: highest mean, then lowest std, then smallest C.
    records.sort(key=lambda r: (-r["cv_macro_f1_mean"], r["cv_macro_f1_std"], r["C"]))
    best = records[0]
    print(f"  [binary] BEST -> C={best['C']}  (CV macro-F1 {best['cv_macro_f1_mean']:.4f})")
    return best, records


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, labels_order):
    """Return accuracy, macro-F1, and per-class precision/recall/F1 dict."""
    acc = float(accuracy_score(y_true, y_pred))
    macro = float(f1_score(y_true, y_pred, labels=labels_order, average="macro", zero_division=0))
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_order, average=None, zero_division=0
    )
    per_class = {
        lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])}
        for i, lab in enumerate(labels_order)
    }
    return acc, macro, per_class


def majority_floor_macro_f1(y_true, labels_order):
    """Macro-F1 of the constant majority-class predictor (context baseline only)."""
    maj = Counter(y_true).most_common(1)[0][0]
    y_pred = [maj] * len(y_true)
    return float(f1_score(y_true, y_pred, labels=labels_order, average="macro", zero_division=0)), maj


# --------------------------------------------------------------------------------------
# Emission
# --------------------------------------------------------------------------------------
def write_jsonl(path: Path, ids, preds):
    """Write {"id","pred"} lines with stable key ordering."""
    with open(path, "w") as f:
        for i, p in zip(ids, preds):
            f.write(json.dumps({"id": i, "pred": p}, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> int:
    t0 = time.time()
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Python {sys.version.split()[0]} | sklearn {sklearn.__version__} | numpy {np.__version__}")
    print(f"Loading gold dataset from {DATA_DIR} ...")
    ds = load_from_disk(str(DATA_DIR))
    train, val = ds["train"], ds["validation"]
    assert len(val) == 3078, f"unexpected validation size {len(val)}"

    # ---- Build views ----
    # Binary (primary): SUPPORT vs CONTRADICT, evidence-bearing pairs only.
    tr_ids_bin, tr_rows_bin, tr_y_bin, tr_g_bin = build_view(train, {"SUPPORT", "CONTRADICT"})
    val_ids_bin, val_rows_bin, val_y_bin, _ = build_view(val, {"SUPPORT", "CONTRADICT"})
    assert len(val_ids_bin) == 338, f"unexpected binary val size {len(val_ids_bin)}"
    print(f"Binary  train={len(tr_ids_bin)}  val={len(val_ids_bin)}  "
          f"(train {Counter(tr_y_bin)}, val {Counter(val_y_bin)})")

    # 3-way (secondary): all labels, all pairs.
    tr_ids_all, tr_rows_all, tr_y_all, tr_g_all = build_view(train, {"SUPPORT", "CONTRADICT", "NOINFO"})
    val_ids_all, val_rows_all, val_y_all, _ = build_view(val, {"SUPPORT", "CONTRADICT", "NOINFO"})
    assert len(val_ids_all) == 3078
    print(f"3-way   train={len(tr_ids_all)}  val={len(val_ids_all)}")

    # ---- BINARY (primary, gated): frozen-embedding [u;v;|u-v|] representation ----
    print(f"\n=== Loading frozen encoder {ENCODER_ID} (offline, CPU, eval) ===")
    load_encoder()
    print(f"  torch {_ENC['torch_version']} | transformers {_ENC['transformers_version']}")
    # Encode every distinct claim / evidence text ONCE, in fixed sorted order.
    all_bin_texts = (
        [r["text_1"] or "" for r in tr_rows_bin] + [r["text_2"] or "" for r in tr_rows_bin]
        + [r["text_1"] or "" for r in val_rows_bin] + [r["text_2"] or "" for r in val_rows_bin]
    )
    print(f"  encoding {len(set(all_bin_texts))} unique texts "
          f"({len(tr_rows_bin)} train + {len(val_rows_bin)} val pairs) ...")
    emb_map = encode_unique(all_bin_texts)
    Xtr_bin = pair_features(tr_rows_bin, emb_map)   # (957, 1152)
    Xval_bin = pair_features(val_rows_bin, emb_map)  # (338, 1152)
    print(f"  binary feature matrix: train {Xtr_bin.shape}, val {Xval_bin.shape}")

    print("\n=== Binary head selection (C only; stratified GROUP 5-fold CV on TRAIN) ===")
    best_bin, bin_records = select_binary_C(Xtr_bin, tr_y_bin, tr_g_bin,
                                            BINARY_C_GRID, BINARY_LABELS)

    # Refit winner on FULL binary train, predict validation ONCE.
    clf_bin = make_binary_head(best_bin["C"])
    clf_bin.fit(Xtr_bin, tr_y_bin)
    val_pred_bin = list(clf_bin.predict(Xval_bin))
    assert all(p in BINARY_LABELS for p in val_pred_bin)

    acc_bin, macro_bin, per_class_bin = compute_metrics(val_y_bin, val_pred_bin, BINARY_LABELS)
    floor_bin, maj_label = majority_floor_macro_f1(val_y_bin, BINARY_LABELS)
    print(f"\nBinary VAL: accuracy={acc_bin:.4f}  macro-F1={macro_bin:.4f}  "
          f"(majority-floor macro-F1={floor_bin:.4f}, majority={maj_label})")
    for lab in BINARY_LABELS:
        c = per_class_bin[lab]
        print(f"    {lab:<11} P={c['precision']:.3f} R={c['recall']:.3f} F1={c['f1']:.3f}")

    # Degeneracy diagnostic (idea I55): confusion matrix of the CV-selected head on
    # validation. A near-constant / collapsed small-C head is visible here (one predicted
    # column empty, or predictions dominated by a single label) rather than silently
    # accepted. Rows = gold, cols = predicted, in BINARY_LABELS order.
    cm_bin = confusion_matrix(val_y_bin, val_pred_bin, labels=BINARY_LABELS).tolist()
    pred_counts_bin = dict(Counter(val_pred_bin))
    is_constant_pred = len(set(val_pred_bin)) == 1
    print(f"  confusion (rows gold {BINARY_LABELS}, cols pred): {cm_bin}")
    print(f"  predicted-label counts: {pred_counts_bin}"
          f"{'  [WARNING: constant/degenerate predictor]' if is_constant_pred else ''}")

    # ---- Model selection: 3-WAY (train-only grouped CV, lean grid) ----
    print("\n=== 3-way model selection (stratified GROUP 5-fold CV on TRAIN only) ===")
    best_all, all_records = select_model(tr_rows_all, tr_y_all, tr_g_all, THREEWAY_LABELS,
                                         "3way", rich=False)

    Xtr_all = [make_text(r, best_all["text_mode"]) for r in tr_rows_all]
    Xval_all = [make_text(r, best_all["text_mode"]) for r in val_rows_all]
    pipe_all = make_pipeline(best_all["text_mode"], best_all["vec_kind"], best_all["clf_kind"],
                             best_all["C"], class_weight=best_all["class_weight"], n_classes=3)
    pipe_all.fit(Xtr_all, tr_y_all)
    val_pred_all = list(pipe_all.predict(Xval_all))
    assert all(p in THREEWAY_LABELS for p in val_pred_all)

    acc_all, macro_all, per_class_all = compute_metrics(val_y_all, val_pred_all, THREEWAY_LABELS)
    print(f"\n3-way VAL: accuracy={acc_all:.4f}  macro-F1={macro_all:.4f}")
    for lab in THREEWAY_LABELS:
        c = per_class_all[lab]
        print(f"    {lab:<11} P={c['precision']:.3f} R={c['recall']:.3f} F1={c['f1']:.3f}")

    # ---- Emit artifacts ----
    print("\n=== Emitting artifacts ===")
    bin_path = RESULTS_DIR / "predictions_binary_val.jsonl"
    three_path = RESULTS_DIR / "predictions_threeway_val.jsonl"
    write_jsonl(bin_path, val_ids_bin, val_pred_bin)
    write_jsonl(three_path, val_ids_all, val_pred_all)
    print(f"  wrote {bin_path.name} ({len(val_ids_bin)} lines)")
    print(f"  wrote {three_path.name} ({len(val_ids_all)} lines)")

    elapsed = time.time() - t0

    metrics = {
        "binary": {
            "accuracy": acc_bin,
            "macro_f1": macro_bin,
            "per_class": {
                "SUPPORT": per_class_bin["SUPPORT"],
                "CONTRADICT": per_class_bin["CONTRADICT"],
            },
            # Provenance-only degeneracy diagnostic (idea I55): confusion matrix and
            # predicted-label counts of the CV-selected head on validation. Rows = gold,
            # cols = predicted, ordered by BINARY_LABELS. Not read/gated by the scorer.
            "confusion_matrix": {
                "labels_order": list(BINARY_LABELS),
                "rows_gold_cols_pred": cm_bin,
                "predicted_label_counts": pred_counts_bin,
                "is_constant_predictor": is_constant_pred,
            },
        },
        "threeway": {
            "accuracy": acc_all,
            "macro_f1": macro_all,
            "per_class": per_class_all,
        },
        "seed": SEED,
        "sklearn_version": sklearn.__version__,
        "model": {
            # PRIMARY (binary, gated): frozen-embedding interaction + linear head.
            "vectorizer": (
                f"frozen {ENCODER_ID} mean-pooled+L2 384-d; "
                f"interaction [u;v;|u-v|] (1152-d)"
            ),
            "classifier": (
                f"LogisticRegression(C={best_bin['C']}, class_weight=balanced, "
                f"solver=liblinear)"
            ),
            # SECONDARY (3-way, un-gated diagnostic): unchanged TF-IDF pipeline (I42).
            "threeway_vectorizer": f"TfidfVectorizer[{best_all['vec_kind']}|{best_all['text_mode']}]",
            "threeway_classifier": f"{best_all['clf_kind']}(C={best_all['C']})",
        },
        "encoder": {
            "id": ENCODER_ID,
            "snapshot": _ENC.get("snapshot", ENCODER_ID),
            "pooling": "attention-mask mean pooling over last_hidden_state, L2-normalized",
            "interaction": "[u ; v ; |u - v|] (1152-d)",
            "offline": True,
            "local_files_only": True,
            "fine_tuned": False,
            "torch_version": _ENC.get("torch_version"),
            "transformers_version": _ENC.get("transformers_version"),
            "max_len": ENCODE_MAX_LEN,
            "batch_size": ENCODE_BATCH,
        },
        # Provenance / context baselines (never the trusted score).
        "context_baselines": {
            "binary_majority_floor_macro_f1": floor_bin,
            "binary_majority_label": maj_label,
        },
        "selection": {
            "binary_best": best_bin,           # {C, cv_macro_f1_mean, cv_macro_f1_std}
            "threeway_best": best_all,
            "cv_folds": N_FOLDS,
            "binary_C_grid": bin_records,      # frozen-embedding head CV over C
            "threeway_grid": all_records,
        },
    }
    metrics_path = RESULTS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  wrote {metrics_path.name}")

    run_meta = {
        "seed": SEED,
        "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "torch_version": _ENC.get("torch_version"),
        "transformers_version": _ENC.get("transformers_version"),
        "encoder_id": ENCODER_ID,
        "encoder_offline": True,
        "encoder_local_files_only": True,
        "binary_representation": "frozen MiniLM [u ; v ; |u - v|] (1152-d)",
        "threeway_representation": "TF-IDF + linear (unchanged; un-gated diagnostic)",
        "cpu_only": True,
        "single_threaded": True,
        "entrypoint": "code/run_experiment.py",
        "reproduce_cmd": "OMP_NUM_THREADS=1 python code/run_experiment.py",
        "wall_clock_seconds": round(elapsed, 2),  # provenance only; not scored
        "n_train_binary": len(tr_ids_bin),
        "n_val_binary": len(val_ids_bin),
        "n_train_threeway": len(tr_ids_all),
        "n_val_threeway": len(val_ids_all),
    }
    meta_path = RESULTS_DIR / "run_meta.json"
    with open(meta_path, "w") as f:
        json.dump(run_meta, f, indent=2)
    print(f"  wrote {meta_path.name}")

    # ---- Self-validation ----
    print("\n=== Self-validation ===")
    gold_bin_ids = set(val_ids_bin)
    gold_all_ids = set(val_ids_all)

    emitted_bin = [json.loads(l) for l in open(bin_path)]
    emitted_bin_ids = [o["id"] for o in emitted_bin]
    assert len(emitted_bin_ids) == len(set(emitted_bin_ids)), "duplicate ids in binary file"
    assert set(emitted_bin_ids) == gold_bin_ids, "binary id set != gold binary id set"
    assert all(o["pred"] in BINARY_LABELS for o in emitted_bin), "illegal binary label"

    emitted_all = [json.loads(l) for l in open(three_path)]
    emitted_all_ids = [o["id"] for o in emitted_all]
    assert len(emitted_all_ids) == len(set(emitted_all_ids)), "duplicate ids in 3-way file"
    assert set(emitted_all_ids) == gold_all_ids, "3-way id set != gold full id set"
    assert all(o["pred"] in THREEWAY_LABELS for o in emitted_all), "illegal 3-way label"

    # Recompute binary macro-F1 from emitted file vs gold; assert beats majority floor.
    gold_map = dict(zip(val_ids_bin, val_y_bin))
    recomputed_true = [gold_map[o["id"]] for o in emitted_bin]
    recomputed_pred = [o["pred"] for o in emitted_bin]
    recomputed_macro = f1_score(recomputed_true, recomputed_pred, labels=BINARY_LABELS,
                                average="macro", zero_division=0)
    assert abs(recomputed_macro - macro_bin) < 1e-9, "self-report macro-F1 mismatch"
    assert recomputed_macro > floor_bin, "binary macro-F1 does not beat majority floor"
    print(f"  id-set equality: OK (binary {len(gold_bin_ids)}, 3-way {len(gold_all_ids)})")
    print(f"  legal labels: OK")
    print(f"  recomputed binary macro-F1 = {recomputed_macro:.4f} > majority floor {floor_bin:.4f}: OK")

    print(f"\nDone in {elapsed:.1f}s. Binary macro-F1 = {macro_bin:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
