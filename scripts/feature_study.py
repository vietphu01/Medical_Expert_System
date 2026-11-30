"""Research runner for feature selection (RQ2), PCA variance sweep (RQ1), and
matched-sensitivity ML vs rule-fusion / ILPD comparisons (RQ3).

All experiments run strictly on locked development partitions (seed 42) from
manifests/t04_split_manifest.json and manifests/t05_split_manifest.json without
ever parsing holdout rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
import shlex
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

import numpy as np

from medical_expert.data.ckd import CKD_COLUMNS, CKD_NOMINAL, CKD_NUMERIC_CATEGORIES
from medical_expert.data.ilpd import ILPD_COLUMNS
from medical_expert.data.loaders import CLEVELAND_COLUMNS, PIMA_COLUMNS, Sample
from medical_expert.data.pipeline import DEFAULT_SEED, fit_preprocessor
from medical_expert.expert.fusion import fusion_scores
from medical_expert.expert.fuzzy import fuzzy_membership
from medical_expert.ml.metrics import aggregate_metrics, binary_metrics
from medical_expert.ml.runtime import CONFIG, new_model
from scripts.train import (
    COUNT_METRICS,
    METRIC_FIELDS,
    PREDICTION_FIELDS,
    ROOT,
    SOURCE_FILES,
    THRESHOLD,
    manifests,
    metric_rows,
    read_json,
    write_csv,
    write_json,
)


ALL_DATASETS = ("cleveland", "pima", "ilpd", "ckd")
SCHEMAS = {
    "cleveland": (
        CLEVELAND_COLUMNS,
        ("age", "trestbps", "chol"),
        {
            "sex": (0, 1),
            "cp": (1, 2, 3, 4),
            "fbs": (0, 1),
            "restecg": (0, 1, 2),
            "exang": (0, 1),
            "slope": (1, 2, 3),
            "thal": (3, 6, 7),
        },
    ),
    "pima": (PIMA_COLUMNS, ("plas", "mass", "age"), {}),
    "ilpd": (ILPD_COLUMNS, ("TB", "ALB", "Age"), {"Gender": ("Female", "Male")}),
    "ckd": (
        CKD_COLUMNS,
        ("sc", "bp", "age"),
        {**CKD_NOMINAL, **CKD_NUMERIC_CATEGORIES},
    ),
}
PIMA_MISSING_ZEROS = frozenset({"plas", "pres", "skin", "insu", "mass"})
LABEL_MAPS = {
    "cleveland": {"0": 0, "1": 1, "2": 1, "3": 1, "4": 1},
    "pima": {"tested_negative": 0, "tested_positive": 1},
    "ilpd": {"1": 1, "2": 0},
    "ckd": {"ckd": 1, "notckd": 0},
}
V1_RAW_TO_FEATURE = {
    "cleveland": (("age", "age"), ("trestbps", "bp"), ("chol", "chol")),
    "pima": (("plas", "glucose"), ("mass", "bmi"), ("age", "age")),
}
PCA_VARIANCE_TARGETS = (0.50, 0.70, 0.85, 0.95)
TIE_TOL = 1e-12

FOLD_DETAIL_FIELDS = (
    "dataset",
    "experiment",
    "variant",
    "fold",
    "cal_fold",
    "n_train",
    "n_val",
    "selected_features",
    "n_components",
    "target_variance",
    "achieved_variance",
    "complete_cases",
    "complete_rate",
    "threshold",
    "target_recall",
    "achieved_recall",
    "roc_auc",
    "delta_roc_auc_vs_baseline",
    "f1",
    "tp",
    "fp",
    "fn",
    "tn",
    "n_covered",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_t06_labels(t06_dir: Path, dataset: str, split: dict) -> dict[str, int]:
    """Verify T06 metadata/manifest and return validation y_true keyed by sample_id."""
    meta = read_json(t06_dir / "metadata.json")
    cv_splits = read_json(t06_dir / "split_manifest.json")
    if cv_splits.get(dataset) != split:
        raise ValueError(f"{dataset}: T06 split_manifest does not match committed manifest")
    ds_meta = meta.get("datasets", {}).get(dataset, {})
    source_sha = ds_meta.get("source_metadata", {}).get("source", {}).get("sha256")
    if source_sha != split["source_sha256"]:
        raise ValueError(f"{dataset}: T06 source SHA-256 does not match manifest")

    labels: dict[str, int] = {}
    with (t06_dir / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (
                row["dataset"] != dataset
                or row["split"] != "validation"
                or row["experiment"] != "ml"
                or row["variant"] != "logistic"
            ):
                continue
            sid = row["sample_id"]
            if sid in labels:
                raise ValueError(f"{dataset}: duplicate T06 validation label for {sid}")
            val = int(row["y_true"])
            if val not in (0, 1):
                raise ValueError(f"{dataset}: non-binary T06 label for {sid}")
            labels[sid] = val
    if set(labels) != set(split["train_ids"]):
        raise ValueError(f"{dataset}: T06 labels do not match manifest train_ids")
    return labels


def load_development_dataset(
    path: Path,
    dataset: str,
    split: dict,
    *,
    t06_dir: Path | None = None,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, list[str], dict, str]:
    """Load only manifest train_ids from raw source after SHA-256 verification.

    Holdout rows (test_ids) are skipped before parsing feature values or labels.
    """
    columns, _, categories = SCHEMAS[dataset]
    raw = Path(path).read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    if file_sha != split["source_sha256"]:
        raise ValueError(
            f"{dataset}: checksum mismatch (expected {split['source_sha256']}, got {file_sha})"
        )

    ids = list(split["train_ids"])
    allowed = set(ids)
    test_ids = set(split["test_ids"])
    if len(ids) != len(allowed) or allowed & test_ids:
        raise ValueError(f"{dataset}: invalid train/test partition in manifest")

    t06_labels = None
    label_source = "source_filtered"
    if t06_dir is not None and (Path(t06_dir) / "predictions.csv").exists():
        t06_labels = load_t06_labels(Path(t06_dir), dataset, split)
        label_source = "t06_validation_logistic"

    lines = iter(io.StringIO(raw.decode("utf-8-sig")))
    if dataset == "pima":
        for line in lines:
            if line.strip().lower() == "@data":
                break
        else:
            raise ValueError("pima: missing @data header")
    if dataset == "ckd":
        header = tuple(field.strip() for field in next(csv.reader([next(lines)])))
        if header != columns:
            raise ValueError("ckd: unexpected CSV header")

    cases: dict[str, list] = {}
    parsed_labels: dict[str, int] = {}
    label_map = LABEL_MAPS[dataset]
    records = (line for line in lines if line.strip() and not line.lstrip().startswith("%"))
    for number, line in enumerate(records, 1):
        key = f"{dataset}:{number:04d}"
        if key not in allowed:
            continue
        row = next(csv.reader([line], strict=True))
        if len(row) != len(columns):
            raise ValueError(f"{dataset}: unexpected column count at row {number}")
        values = []
        for name, token in zip(columns[:-1], row[:-1], strict=True):
            value = token.strip()
            if value in ("", "?", "NaN"):
                values.append(None)
                continue
            levels = categories.get(name)
            if levels is None or not isinstance(levels[0], str):
                value = float(value)
                if not np.isfinite(value):
                    raise ValueError(f"{dataset}: non-finite number for {name} at {key}")
            if levels is not None and value not in levels:
                raise ValueError(f"{dataset}: unknown category {value!r} for {name} at {key}")
            if dataset == "pima" and name in PIMA_MISSING_ZEROS and value == 0:
                value = None
            values.append(value)
        cases[key] = values
        if t06_labels is None:
            raw_label = row[-1].strip()
            if raw_label not in label_map:
                raise ValueError(f"{dataset}: invalid label {raw_label!r} at {key}")
            parsed_labels[key] = label_map[raw_label]

    if cases.keys() != allowed:
        raise ValueError(f"{dataset}: missing manifest train IDs in source")

    rows = np.array([cases[key] for key in ids], dtype=object)
    labels_lookup = t06_labels if t06_labels is not None else parsed_labels
    y = np.array([labels_lookup[key] for key in ids], dtype=np.int64)
    return tuple(ids), rows, y, list(columns[:-1]), categories, label_source


def encode(rows: np.ndarray, fit_rows: list[int] | np.ndarray, names: list[str], categories: dict):
    """Fit median/mode imputation, centering, and unit-variance block scaling on fit_rows only."""
    blocks = []
    indices = []
    width = 0
    for name, column in zip(names, rows.T, strict=True):
        levels = categories.get(name)
        if levels is None:
            values = column.astype(float)
            median = np.nanmedian(values[fit_rows])
            if not np.isfinite(median):
                raise ValueError(f"{name}: all training values missing")
            block = np.where(np.isnan(values), median, values)[:, None]
        else:
            counts = [np.count_nonzero(column[fit_rows] == level) for level in levels]
            if max(counts) == 0:
                raise ValueError(f"{name}: no observed training category")
            mode = levels[int(np.argmax(counts))]
            values = np.array([mode if value is None else value for value in column], dtype=object)
            block = np.column_stack([(values == level).astype(float) for level in levels])
        block = block - block[fit_rows].mean(axis=0)
        scale = float(np.sqrt(np.mean(np.sum(block[fit_rows] ** 2, axis=1))))
        if not np.isfinite(scale) or scale == 0.0:
            raise ValueError(f"{name}: undefined scale on training rows")
        blocks.append(block / scale)
        indices.append(np.arange(width, width + block.shape[1]))
        width += block.shape[1]
    return np.column_stack(blocks), indices


def reconstruct(train: np.ndarray, validation: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Fit a rank-at-most-three least squares decoder from the selected encoded columns."""
    sub = train[:, selected]
    u, s, vt = np.linalg.svd(sub, full_matrices=False)
    keep = s > s[0] * max(sub.shape) * np.finfo(float).eps
    target = u[:, keep].T @ train
    if int(keep.sum()) > 3:
        _, _, basis = np.linalg.svd(target, full_matrices=False)
        target = (target @ basis[:3].T) @ basis[:3]
    decoder = (vt[keep].T / s[keep]) @ target
    return validation[:, selected] @ decoder


def train_reconstruction_sse(train: np.ndarray, selected: np.ndarray, total_ss: float) -> float:
    """Exact training SSE of the rank-at-most-3 least squares decoder on train."""
    sub = train[:, selected]
    u, s, _ = np.linalg.svd(sub, full_matrices=False)
    keep = s > s[0] * max(sub.shape) * np.finfo(float).eps
    target = u[:, keep].T @ train
    if int(keep.sum()) > 3:
        _, s_target, _ = np.linalg.svd(target, full_matrices=False)
        explained = float(np.sum(s_target[:3] ** 2))
    else:
        explained = float(np.sum(target ** 2))
    return max(0.0, total_ss - explained)


def select_recon_best_3(train: np.ndarray, groups: list[np.ndarray]) -> tuple[int, int, int]:
    """Select the raw-feature triplet minimizing rank<=3 training reconstruction SSE."""
    total_ss = float(np.sum(train ** 2))
    best_triplet = None
    best_sse = float("inf")
    for triplet in itertools.combinations(range(len(groups)), 3):
        selected = np.concatenate([groups[k] for k in triplet])
        sse = train_reconstruction_sse(train, selected, total_ss)
        if best_triplet is None or sse < best_sse - TIE_TOL:
            best_sse = sse
            best_triplet = triplet
    return best_triplet


def discretize_for_mrmr(
    rows: np.ndarray,
    fit_rows: list[int] | np.ndarray,
    names: list[str],
    categories: dict,
) -> np.ndarray:
    """Discretize training rows only: quartile edges (deduplicated) for numeric, levels for categorical."""
    cols = []
    for name, column in zip(names, rows.T, strict=True):
        col_fit = column[fit_rows]
        levels = categories.get(name)
        if levels is None:
            values = col_fit.astype(float)
            median = np.nanmedian(values)
            if not np.isfinite(median):
                raise ValueError(f"{name}: all training values missing")
            filled = np.where(np.isnan(values), median, values)
            edges = np.unique(np.quantile(filled, [0.25, 0.5, 0.75]))
            codes = np.digitize(filled, edges, right=True).astype(np.int64)
        else:
            counts = [np.count_nonzero(col_fit == level) for level in levels]
            if max(counts) == 0:
                raise ValueError(f"{name}: no observed training category")
            mode = levels[int(np.argmax(counts))]
            level_index = {level: idx for idx, level in enumerate(levels)}
            codes = np.array(
                [level_index[mode if v is None else v] for v in col_fit],
                dtype=np.int64,
            )
        cols.append(codes)
    return np.column_stack(cols)


def mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    """Empirical mutual information I(X; Y) in bits from frequency table."""
    x = np.asarray(x, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    n = len(x)
    if n == 0:
        return 0.0
    _, x_inv = np.unique(x, return_inverse=True)
    _, y_inv = np.unique(y, return_inverse=True)
    nx = int(x_inv.max()) + 1
    ny = int(y_inv.max()) + 1
    joint = np.zeros((nx, ny), dtype=float)
    np.add.at(joint, (x_inv, y_inv), 1.0)
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    ratio = (n * joint[nz]) / (px @ py)[nz]
    mi = float(np.sum((joint[nz] / n) * np.log2(ratio)))
    return max(0.0, mi)


def select_mrmr(discrete_train: np.ndarray, y_train: np.ndarray, k: int = 3) -> tuple[int, ...]:
    """Greedy MID mRMR: maximize I(X_j; y) - mean_{s in S} I(X_j; X_s), tie-breaking by schema order."""
    n_features = discrete_train.shape[1]
    if k > n_features:
        raise ValueError(f"cannot select {k} features from {n_features}")
    relevance = [mutual_information(discrete_train[:, j], y_train) for j in range(n_features)]
    selected: list[int] = []
    pair_cache: dict[tuple[int, int], float] = {}

    def pair_mi(a: int, b: int) -> float:
        key = (a, b) if a <= b else (b, a)
        if key not in pair_cache:
            pair_cache[key] = mutual_information(discrete_train[:, key[0]], discrete_train[:, key[1]])
        return pair_cache[key]

    best_first = 0
    for j in range(1, n_features):
        if relevance[j] > relevance[best_first] + TIE_TOL:
            best_first = j
    selected.append(best_first)

    while len(selected) < k:
        best_j = None
        best_score = -float("inf")
        for j in range(n_features):
            if j in selected:
                continue
            redundancy = fmean(pair_mi(j, s) for s in selected)
            score = relevance[j] - redundancy
            if best_j is None or score > best_score + TIE_TOL:
                best_score = score
                best_j = j
        selected.append(best_j)
    return tuple(selected)


def count_complete_cases(raw_rows: np.ndarray, row_indices: list[int], feature_indices: tuple[int, ...]) -> tuple[int, float]:
    """Count rows having all selected raw features observed (non-None) before imputation."""
    n = len(row_indices)
    if n == 0:
        return 0, 0.0
    complete = sum(
        1 for idx in row_indices if all(raw_rows[idx, col] is not None for col in feature_indices)
    )
    return complete, complete / n


def validate_folds(split: dict, ids: tuple[str, ...]) -> list[tuple[int, list[int], list[int]]]:
    """Return 5 validated (fold_number, train_idx, val_idx) tuples."""
    id_index = {sid: i for i, sid in enumerate(ids)}
    folds = split["folds"]
    if [f["fold"] for f in folds] != [1, 2, 3, 4, 5]:
        raise ValueError("expected folds 1..5 in manifest")
    seen_val = np.zeros(len(ids), dtype=int)
    parsed = []
    for fold in folds:
        train_idx = [id_index[sid] for sid in fold["train_ids"]]
        val_idx = [id_index[sid] for sid in fold["validation_ids"]]
        if sorted(train_idx + val_idx) != list(range(len(ids))):
            raise ValueError(f"fold {fold['fold']} does not partition train_ids")
        seen_val[val_idx] += 1
        parsed.append((fold["fold"], train_idx, val_idx))
    if np.any(seen_val != 1):
        raise ValueError("expected every development ID in exactly one validation fold")
    return parsed


def select_sensitivity_threshold(y_true: np.ndarray, scores: np.ndarray, target_recall: float) -> float:
    """Choose highest threshold achieving >= target_recall on calibration positives (1-based ceil)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=float)
    pos_scores = np.sort(scores[y_true == 1])[::-1]
    if len(pos_scores) == 0:
        raise ValueError("calibration set has no positive cases")
    rank = math.ceil(target_recall * len(pos_scores))
    rank = min(max(rank, 1), len(pos_scores))
    return float(pos_scores[rank - 1])


def evaluate_v1_rules(lock: dict, dataset: str, raw_features: dict[str, float | None]) -> tuple[bool, list[float]]:
    """Evaluate locked V1 boolean fuzzy rules (membership > 0.5) from manifests/t10_lock.json."""
    if lock.get("fuzzy_mode") != "boolean_membership_gt_0.5":
        raise ValueError(f"unexpected V1 fuzzy_mode: {lock.get('fuzzy_mode')}")
    fact_active: dict[str, bool | None] = {}
    for key, (feature, kind, bounds) in lock["facts"][dataset].items():
        val = raw_features.get(feature)
        if val is None:
            fact_active[key] = None
            continue
        if kind == "ramp":
            mu = fuzzy_membership(float(val), float(bounds[0]), float(bounds[1]))
        elif kind == "at_least":
            mu = float(float(val) >= float(bounds))
        elif kind == "between":
            mu = float(float(bounds[0]) <= float(val) <= float(bounds[1]))
        else:
            raise ValueError(f"unexpected fact kind: {kind}")
        fact_active[key] = mu > 0.5

    target_cfs = [
        float(rule["cf"])
        for rule in lock["rules"][dataset]
        if rule.get("target") == dataset and all(fact_active[c] is True for c in rule["conditions"])
    ]
    return bool(target_cfs), target_cfs


def _emit_cv_and_oof_metrics(
    dataset: str,
    experiment: str,
    variant: str,
    n_total: int,
    fold_metric_dicts: list[dict],
    extra_fold_scalars: dict[str, list[float]],
    extra_pooled_counts: dict[str, int],
    oof_truth: list[int],
    oof_pred: list[int],
    oof_scores: list[float],
) -> list[tuple]:
    rows = []
    summary = aggregate_metrics(fold_metric_dicts)
    means = {k: v for k, v in summary.items() if k not in COUNT_METRICS}
    for key, vals in extra_fold_scalars.items():
        mean = fmean(vals)
        std = math.sqrt(fmean((v - mean) ** 2 for v in vals))
        means[key] = (mean, std)
    pooled_counts = {
        k: (sum(f[k] for f in fold_metric_dicts), None) for k in sorted(COUNT_METRICS)
    }
    for key, total in extra_pooled_counts.items():
        pooled_counts[key] = (total, None)
    rows.extend(
        metric_rows(
            dataset,
            variant,
            "cv",
            n_total,
            means | pooled_counts | {"coverage": (1.0, 0.0)},
            experiment=experiment,
            subset="all",
        )
    )
    oof_m, _ = binary_metrics(oof_truth, oof_pred, oof_scores)
    oof_payload = {k: (v, None) for k, v in oof_m.items()} | {"coverage": (1.0, None)}
    for key, total in extra_pooled_counts.items():
        oof_payload[key] = (total, None)
    if "complete_cases" in extra_pooled_counts:
        oof_payload["complete_rate"] = (extra_pooled_counts["complete_cases"] / n_total, None)
    rows.extend(
        metric_rows(
            dataset,
            variant,
            "oof_pooled",
            n_total,
            oof_payload,
            experiment=experiment,
            subset="all",
        )
    )
    return rows


def run_rq2_features(
    dataset: str,
    ids: tuple[str, ...],
    rows: np.ndarray,
    y: np.ndarray,
    names: list[str],
    categories: dict,
    folds: list[tuple[int, list[int], list[int]]],
) -> tuple[list[tuple], list[tuple], list[dict], dict]:
    """RQ2: compare current_3, recon_best_3, mrmr_3 (+ pima_insulin_3 on Pima)."""
    experiment = "rq2_features"
    name_to_idx = {name: i for i, name in enumerate(names)}
    current_idx = tuple(name_to_idx[name] for name in SCHEMAS[dataset][1])
    variants = ["current_3", "recon_best_3", "mrmr_3"]
    if dataset == "pima":
        variants.append("pima_insulin_3")
        pima_insulin_idx = tuple(name_to_idx[name] for name in ("insu", "mass", "age"))

    fold_metrics = {v: [] for v in variants}
    fold_extras = {v: {"complete_rate": [], "delta_roc_auc_vs_current": []} for v in variants}
    pooled_complete = {v: 0 for v in variants}
    oof_store = {v: ([], [], []) for v in variants}
    selection_counts = {v: Counter() for v in variants}
    fold_selected_names = {v: [] for v in variants}

    metric_out: list[tuple] = []
    prediction_out: list[tuple] = []
    detail_out: list[dict] = []

    for fold_num, train_idx, val_idx in folds:
        encoded, groups = encode(rows, train_idx, names, categories)
        x_train, x_val = encoded[train_idx], encoded[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        recon_idx = select_recon_best_3(x_train, groups)
        disc_train = discretize_for_mrmr(rows, train_idx, names, categories)
        mrmr_idx = select_mrmr(disc_train, y_train, k=3)

        variant_triplets = {
            "current_3": current_idx,
            "recon_best_3": recon_idx,
            "mrmr_3": mrmr_idx,
        }
        if dataset == "pima":
            variant_triplets["pima_insulin_3"] = pima_insulin_idx

        current_auc = None
        for variant in variants:
            triplet = variant_triplets[variant]
            selected_names = tuple(names[k] for k in triplet)
            for fname in selected_names:
                selection_counts[variant][fname] += 1
            fold_selected_names[variant].append(list(selected_names))

            sel_cols = np.concatenate([groups[k] for k in triplet])
            model = new_model("logistic").fit(x_train[:, sel_cols], y_train)
            scores = model.predict_proba(x_val[:, sel_cols])
            preds = (scores >= THRESHOLD).astype(int)
            m, _ = binary_metrics(y_val, preds, scores)
            if variant == "current_3":
                current_auc = m["roc_auc"]
            delta_auc = (
                m["roc_auc"] - current_auc
                if m["roc_auc"] is not None and current_auc is not None
                else None
            )
            comp_n, comp_rate = count_complete_cases(rows, val_idx, triplet)

            fold_metrics[variant].append(m)
            fold_extras[variant]["complete_rate"].append(comp_rate)
            if delta_auc is not None:
                fold_extras[variant]["delta_roc_auc_vs_current"].append(delta_auc)
            pooled_complete[variant] += comp_n
            oof_store[variant][0].extend(int(v) for v in y_val)
            oof_store[variant][1].extend(int(v) for v in preds)
            oof_store[variant][2].extend(float(v) for v in scores)

            fold_split = f"cv_fold_{fold_num}"
            metric_out.extend(
                metric_rows(
                    dataset,
                    variant,
                    fold_split,
                    len(val_idx),
                    {k: (v, None) for k, v in m.items()}
                    | {
                        "coverage": (1.0, None),
                        "complete_cases": (comp_n, None),
                        "complete_rate": (comp_rate, None),
                        "delta_roc_auc_vs_current": (delta_auc, None),
                    },
                    experiment=experiment,
                    subset="all",
                )
            )
            for pos, idx in enumerate(val_idx):
                prediction_out.append(
                    (
                        dataset,
                        ids[idx],
                        "validation",
                        experiment,
                        variant,
                        int(y_val[pos]),
                        int(preds[pos]),
                        float(scores[pos]),
                        1,
                    )
                )
            detail_out.append(
                {
                    "dataset": dataset,
                    "experiment": experiment,
                    "variant": variant,
                    "fold": fold_num,
                    "cal_fold": "",
                    "n_train": len(train_idx),
                    "n_val": len(val_idx),
                    "selected_features": "|".join(selected_names),
                    "n_components": "",
                    "target_variance": "",
                    "achieved_variance": "",
                    "complete_cases": comp_n,
                    "complete_rate": comp_rate,
                    "threshold": THRESHOLD,
                    "target_recall": "",
                    "achieved_recall": m["recall"],
                    "roc_auc": m["roc_auc"],
                    "delta_roc_auc_vs_baseline": delta_auc,
                    "f1": m["f1"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "tn": m["tn"],
                    "n_covered": len(val_idx),
                }
            )

    for variant in variants:
        metric_out.extend(
            _emit_cv_and_oof_metrics(
                dataset,
                experiment,
                variant,
                len(ids),
                fold_metrics[variant],
                fold_extras[variant],
                {"complete_cases": pooled_complete[variant]},
                *oof_store[variant],
            )
        )

    # Fit selection procedures on the full development set for concrete feature proposals
    # (strictly for future independent confirmation, never evaluated in-sample).
    all_idx = list(range(len(ids)))
    full_encoded, full_groups = encode(rows, all_idx, names, categories)
    full_recon_idx = select_recon_best_3(full_encoded, full_groups)
    full_disc = discretize_for_mrmr(rows, all_idx, names, categories)
    full_mrmr_idx = select_mrmr(full_disc, y, k=3)
    full_recon_names = [names[k] for k in full_recon_idx]
    full_mrmr_names = [names[k] for k in full_mrmr_idx]
    full_recon_comp, full_recon_rate = count_complete_cases(rows, all_idx, full_recon_idx)
    full_mrmr_comp, full_mrmr_rate = count_complete_cases(rows, all_idx, full_mrmr_idx)

    summary = {
        "n_dev": len(ids),
        "raw_features": names,
        "current_features": list(SCHEMAS[dataset][1]),
        "missing_before_imputation": {
            name: int(sum(v is None for v in col)) for name, col in zip(names, rows.T, strict=True)
        },
        "selection_frequency": {
            v: {name: int(selection_counts[v].get(name, 0)) for name in names if selection_counts[v].get(name, 0) > 0}
            for v in variants
        },
        "selected_by_fold": fold_selected_names,
        "complete_cases_dev": {
            v: {"count": pooled_complete[v], "rate": pooled_complete[v] / len(ids)} for v in variants
        },
        "full_dev_refit_proposal": {
            "recon_best_3": {
                "features": full_recon_names,
                "complete_cases": full_recon_comp,
                "complete_rate": full_recon_rate,
            },
            "mrmr_3": {
                "features": full_mrmr_names,
                "complete_cases": full_mrmr_comp,
                "complete_rate": full_mrmr_rate,
            },
        },
    }
    return metric_out, prediction_out, detail_out, summary


def run_rq1_pca(
    dataset: str,
    ids: tuple[str, ...],
    rows: np.ndarray,
    y: np.ndarray,
    names: list[str],
    categories: dict,
    folds: list[tuple[int, list[int], list[int]]],
) -> tuple[list[tuple], list[tuple], list[dict], dict]:
    """RQ1: logistic on full encoded features vs PCA at 50%, 70%, 85%, 95% variance."""
    experiment = "rq1_pca"
    pca_variants = [(f"pca_var_{int(round(t * 100))}", t) for t in PCA_VARIANCE_TARGETS]
    all_variants = ["full_features"] + [name for name, _ in pca_variants]

    fold_metrics = {v: [] for v in all_variants}
    fold_extras = {
        v: {"delta_roc_auc_vs_full": [], "n_components": [], "achieved_variance": []}
        for v in all_variants
    }
    oof_store = {v: ([], [], []) for v in all_variants}

    metric_out: list[tuple] = []
    prediction_out: list[tuple] = []
    detail_out: list[dict] = []
    encoded_width = None

    for fold_num, train_idx, val_idx in folds:
        encoded, _ = encode(rows, train_idx, names, categories)
        encoded_width = int(encoded.shape[1])
        x_train, x_val = encoded[train_idx], encoded[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Full-feature logistic baseline
        full_model = new_model("logistic").fit(x_train, y_train)
        full_scores = full_model.predict_proba(x_val)
        full_preds = (full_scores >= THRESHOLD).astype(int)
        full_m, _ = binary_metrics(y_val, full_preds, full_scores)
        full_auc = full_m["roc_auc"]

        # Full SVD on centered, block-scaled training matrix
        _, singular, vt = np.linalg.svd(x_train, full_matrices=False)
        total_var = float(np.sum(singular ** 2))
        shares = (singular ** 2) / total_var
        cum_shares = np.cumsum(shares)

        runs = [
            ("full_features", x_train.shape[1], 1.0, 1.0, full_scores, full_preds, full_m),
        ]
        for variant, target in pca_variants:
            # Smallest k such that cumulative variance >= target
            k = int(np.searchsorted(cum_shares, target - 1e-15, side="left")) + 1
            k = min(k, len(singular))
            achieved = float(cum_shares[k - 1])
            axes = vt[:k]
            z_train = x_train @ axes.T
            z_val = x_val @ axes.T
            model = new_model("logistic").fit(z_train, y_train)
            scores = model.predict_proba(z_val)
            preds = (scores >= THRESHOLD).astype(int)
            m, _ = binary_metrics(y_val, preds, scores)
            runs.append((variant, k, target, achieved, scores, preds, m))

        fold_split = f"cv_fold_{fold_num}"
        for variant, k, target, achieved, scores, preds, m in runs:
            delta_auc = m["roc_auc"] - full_auc if (m["roc_auc"] is not None and full_auc is not None) else None
            fold_metrics[variant].append(m)
            if delta_auc is not None:
                fold_extras[variant]["delta_roc_auc_vs_full"].append(delta_auc)
            fold_extras[variant]["n_components"].append(float(k))
            fold_extras[variant]["achieved_variance"].append(float(achieved))
            oof_store[variant][0].extend(int(v) for v in y_val)
            oof_store[variant][1].extend(int(v) for v in preds)
            oof_store[variant][2].extend(float(v) for v in scores)

            metric_out.extend(
                metric_rows(
                    dataset,
                    variant,
                    fold_split,
                    len(val_idx),
                    {key: (val, None) for key, val in m.items()}
                    | {
                        "coverage": (1.0, None),
                        "n_components": (k, None),
                        "achieved_variance": (achieved, None),
                        "delta_roc_auc_vs_full": (delta_auc, None),
                    },
                    experiment=experiment,
                    subset="all",
                )
            )
            for pos, idx in enumerate(val_idx):
                prediction_out.append(
                    (
                        dataset,
                        ids[idx],
                        "validation",
                        experiment,
                        variant,
                        int(y_val[pos]),
                        int(preds[pos]),
                        float(scores[pos]),
                        1,
                    )
                )
            detail_out.append(
                {
                    "dataset": dataset,
                    "experiment": experiment,
                    "variant": variant,
                    "fold": fold_num,
                    "cal_fold": "",
                    "n_train": len(train_idx),
                    "n_val": len(val_idx),
                    "selected_features": "ALL" if variant == "full_features" else f"PCA(k={k})",
                    "n_components": k,
                    "target_variance": target,
                    "achieved_variance": achieved,
                    "complete_cases": "",
                    "complete_rate": "",
                    "threshold": THRESHOLD,
                    "target_recall": "",
                    "achieved_recall": m["recall"],
                    "roc_auc": m["roc_auc"],
                    "delta_roc_auc_vs_baseline": delta_auc,
                    "f1": m["f1"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "tn": m["tn"],
                    "n_covered": len(val_idx),
                }
            )

    summary = {"encoded_width": encoded_width, "raw_feature_n": len(names), "variants": {}}
    for variant in all_variants:
        metric_out.extend(
            _emit_cv_and_oof_metrics(
                dataset,
                experiment,
                variant,
                len(ids),
                fold_metrics[variant],
                fold_extras[variant],
                {},
                *oof_store[variant],
            )
        )
        aucs = [m["roc_auc"] for m in fold_metrics[variant]]
        ks = [int(v) for v in fold_extras[variant]["n_components"]]
        ach = fold_extras[variant]["achieved_variance"]
        summary["variants"][variant] = {
            "mean_roc_auc": fmean(aucs),
            "std_roc_auc": math.sqrt(fmean((v - fmean(aucs)) ** 2 for v in aucs)),
            "fold_roc_auc": aucs,
            "n_components_by_fold": ks,
            "achieved_variance_by_fold": ach,
        }
    return metric_out, prediction_out, detail_out, summary


def reproduce_t09_milestone(t09_dir: Path) -> dict:
    """Reproduce historical T09 validation/ablation table from predictions.csv."""
    pred_path = Path(t09_dir) / "predictions.csv"
    if not pred_path.exists():
        return {"available": False}
    with pred_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    out = {"available": True, "predictions_sha256": sha256_file(pred_path), "datasets": {}}
    for ds in ("cleveland", "pima"):
        by_var = {"ml": {}, "combined_new": {}}
        for r in rows:
            if (
                r["dataset"] == ds
                and r["split"] == "validation"
                and r["experiment"] == "ablation"
                and r["variant"] in by_var
            ):
                by_var[r["variant"]][r["sample_id"]] = (
                    int(r["y_true"]),
                    int(r["y_pred"]),
                    float(r["score"]),
                    int(r["covered"]),
                )
        if set(by_var["ml"]) != set(by_var["combined_new"]):
            raise ValueError(f"T09 {ds}: ID mismatch between ml and combined_new")
        ml_tp = sum(1 for y, yp, _, _ in by_var["ml"].values() if y == 1 and yp == 1)
        ml_fp = sum(1 for y, yp, _, _ in by_var["ml"].values() if y == 0 and yp == 1)
        cb_tp = sum(1 for y, yp, _, _ in by_var["combined_new"].values() if y == 1 and yp == 1)
        cb_fp = sum(1 for y, yp, _, _ in by_var["combined_new"].values() if y == 0 and yp == 1)
        pos_scores = sorted((s for y, _, s, _ in by_var["ml"].values() if y == 1), reverse=True)
        matched_thr = pos_scores[cb_tp - 1]
        eq_tp = sum(1 for y, _, s, _ in by_var["ml"].values() if y == 1 and s >= matched_thr)
        eq_fp = sum(1 for y, _, s, _ in by_var["ml"].values() if y == 0 and s >= matched_thr)
        out["datasets"][ds] = {
            "n": len(by_var["ml"]),
            "n_pos": len(pos_scores),
            "n_neg": len(by_var["ml"]) - len(pos_scores),
            "n_covered": sum(cov for _, _, _, cov in by_var["combined_new"].values()),
            "ml_at_0_5": {"tp": ml_tp, "fp": ml_fp},
            "combined_new_at_0_5": {"tp": cb_tp, "fp": cb_fp},
            "ml_at_combined_recall": {
                "threshold": matched_thr,
                "tp": eq_tp,
                "fp": eq_fp,
            },
        }
    return out


def reproduce_t06_ilpd_milestone(t06_dir: Path) -> dict:
    """Reproduce historical T06 ILPD OOF milestone at 90% target sensitivity."""
    pred_path = Path(t06_dir) / "predictions.csv"
    if not pred_path.exists():
        return {"available": False}
    ilpd = []
    with pred_path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if (
                r["dataset"] == "ilpd"
                and r["split"] == "validation"
                and r["experiment"] == "ml"
                and r["variant"] == "logistic"
            ):
                ilpd.append((int(r["y_true"]), float(r["score"])))
    if not ilpd:
        return {"available": False}
    y_arr = np.array([v[0] for v in ilpd], dtype=np.int64)
    s_arr = np.array([v[1] for v in ilpd], dtype=float)
    thr = select_sensitivity_threshold(y_arr, s_arr, 0.90)
    preds = (s_arr >= thr).astype(int)
    m, _ = binary_metrics(y_arr, preds, s_arr)
    return {
        "available": True,
        "predictions_sha256": sha256_file(pred_path),
        "threshold": thr,
        "n": len(ilpd),
        "n_pos": int(np.sum(y_arr == 1)),
        "n_neg": int(np.sum(y_arr == 0)),
        "tp": m["tp"],
        "fp": m["fp"],
        "fn": m["fn"],
        "tn": m["tn"],
        "recall": m["recall"],
    }


def run_rq3_rules(
    dataset: str,
    ids: tuple[str, ...],
    rows: np.ndarray,
    y: np.ndarray,
    names: list[str],
    folds: list[tuple[int, list[int], list[int]]],
    lock: dict,
    *,
    target_recall: float = 0.75,
) -> tuple[list[tuple], list[tuple], list[dict], dict]:
    """RQ3: 3-part fold rotation comparing V1 ML vs ML + locked V1 rules at 0.5 and 75% target sensitivity."""
    experiment = "rq3_rules"
    name_to_idx = {name: i for i, name in enumerate(names)}
    mapping = V1_RAW_TO_FEATURE[dataset]
    feature_order = tuple(target_name for _, target_name in mapping)
    model_variant = lock["selected"][dataset]  # gaussian_nb for cleveland, knn for pima

    samples = []
    raw_feature_dicts = []
    for i, sid in enumerate(ids):
        feat_dict = {target_name: rows[i, name_to_idx[raw_name]] for raw_name, target_name in mapping}
        raw_feature_dicts.append(feat_dict)
        samples.append(Sample(sid, feat_dict, int(y[i])))

    val_by_fold = {fold_num: val_idx for fold_num, _, val_idx in folds}
    variants = ("ml_t05", "combined_new_t05", "ml_target75", "combined_new_target75")
    fold_metrics = {v: [] for v in variants}
    fold_extras = {v: {"threshold": [], "n_covered": []} for v in variants}
    oof_store = {v: ([], [], []) for v in variants}
    total_covered = 0

    metric_out: list[tuple] = []
    prediction_out: list[tuple] = []
    detail_out: list[dict] = []

    for eval_fold in range(1, 6):
        cal_fold = (eval_fold % 5) + 1
        train_folds = [f for f in range(1, 6) if f not in (eval_fold, cal_fold)]
        train_idx = sorted(idx for f in train_folds for idx in val_by_fold[f])
        cal_idx = val_by_fold[cal_fold]
        eval_idx = val_by_fold[eval_fold]

        train_samples = [samples[i] for i in train_idx]
        cal_samples = [samples[i] for i in cal_idx]
        eval_samples = [samples[i] for i in eval_idx]

        prep = fit_preprocessor(train_samples, feature_order)
        x_train = prep.transform(train_samples)
        y_train = np.array([s.y for s in train_samples], dtype=np.int64)
        model = new_model(model_variant).fit(x_train, y_train)

        def score_subset(sub_idx: list[int], sub_samples: list[Sample]):
            x_sub = prep.transform(sub_samples)
            y_sub = np.array([s.y for s in sub_samples], dtype=np.int64)
            ml_scores = model.predict_proba(x_sub).astype(float)
            cb_scores = np.empty_like(ml_scores)
            covered_flags = np.zeros(len(sub_idx), dtype=np.int64)
            for pos, global_i in enumerate(sub_idx):
                matched, cfs = evaluate_v1_rules(lock, dataset, raw_feature_dicts[global_i])
                fused = fusion_scores(float(ml_scores[pos]), cfs)
                cb_scores[pos] = fused["combined_new"]
                covered_flags[pos] = int(matched)
            return y_sub, ml_scores, cb_scores, covered_flags

        y_cal, cal_ml, cal_cb, _ = score_subset(cal_idx, cal_samples)
        y_eval, eval_ml, eval_cb, eval_cov = score_subset(eval_idx, eval_samples)
        n_cov_eval = int(np.sum(eval_cov))
        total_covered += n_cov_eval

        thr_ml = select_sensitivity_threshold(y_cal, cal_ml, target_recall)
        thr_cb = select_sensitivity_threshold(y_cal, cal_cb, target_recall)

        eval_specs = (
            ("ml_t05", eval_ml, THRESHOLD, None),
            ("combined_new_t05", eval_cb, THRESHOLD, None),
            ("ml_target75", eval_ml, thr_ml, target_recall),
            ("combined_new_target75", eval_cb, thr_cb, target_recall),
        )
        fold_split = f"cv_fold_{eval_fold}"
        for variant, scores, thr, tgt in eval_specs:
            preds = (scores >= thr).astype(int)
            m, _ = binary_metrics(y_eval, preds, scores)
            fold_metrics[variant].append(m)
            fold_extras[variant]["threshold"].append(float(thr))
            fold_extras[variant]["n_covered"].append(float(n_cov_eval))
            oof_store[variant][0].extend(int(v) for v in y_eval)
            oof_store[variant][1].extend(int(v) for v in preds)
            oof_store[variant][2].extend(float(v) for v in scores)

            metric_out.extend(
                metric_rows(
                    dataset,
                    variant,
                    fold_split,
                    len(eval_idx),
                    {k: (v, None) for k, v in m.items()}
                    | {
                        "coverage": (n_cov_eval / len(eval_idx), None),
                        "n_covered": (n_cov_eval, None),
                        "threshold": (float(thr), None),
                    },
                    experiment=experiment,
                    subset="all",
                )
            )
            for pos, idx in enumerate(eval_idx):
                prediction_out.append(
                    (
                        dataset,
                        ids[idx],
                        "validation",
                        experiment,
                        variant,
                        int(y_eval[pos]),
                        int(preds[pos]),
                        float(scores[pos]),
                        int(eval_cov[pos]),
                    )
                )
            detail_out.append(
                {
                    "dataset": dataset,
                    "experiment": experiment,
                    "variant": variant,
                    "fold": eval_fold,
                    "cal_fold": cal_fold,
                    "n_train": len(train_idx),
                    "n_val": len(eval_idx),
                    "selected_features": "|".join(feature_order),
                    "n_components": "",
                    "target_variance": "",
                    "achieved_variance": "",
                    "complete_cases": "",
                    "complete_rate": "",
                    "threshold": float(thr),
                    "target_recall": "" if tgt is None else tgt,
                    "achieved_recall": m["recall"],
                    "roc_auc": m["roc_auc"],
                    "delta_roc_auc_vs_baseline": "",
                    "f1": m["f1"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "tn": m["tn"],
                    "n_covered": n_cov_eval,
                }
            )

    summary = {
        "model_variant": model_variant,
        "feature_order": list(feature_order),
        "target_recall": target_recall,
        "n_covered_total": total_covered,
        "coverage_total": total_covered / len(ids),
        "variants": {},
    }
    for variant in variants:
        metric_out.extend(
            _emit_cv_and_oof_metrics(
                dataset,
                experiment,
                variant,
                len(ids),
                fold_metrics[variant],
                {"threshold": fold_extras[variant]["threshold"]},
                {"n_covered": total_covered},
                *oof_store[variant],
            )
        )
        oof_m, _ = binary_metrics(*oof_store[variant])
        summary["variants"][variant] = {
            "pooled": oof_m,
            "thresholds_by_fold": fold_extras[variant]["threshold"],
            "shortfall_vs_target": (
                None if not variant.endswith("target75") else target_recall - oof_m["recall"]
            ),
        }
    return metric_out, prediction_out, detail_out, summary


def run_rq3_ilpd(
    ids: tuple[str, ...],
    rows: np.ndarray,
    y: np.ndarray,
    names: list[str],
    categories: dict,
    folds: list[tuple[int, list[int], list[int]]],
    *,
    target_recall: float = 0.90,
) -> tuple[list[tuple], list[tuple], list[dict], dict]:
    """RQ3 ILPD: 3-part fold rotation comparing current_3 vs mrmr_3 logistic at 0.5 and 90% target recall."""
    dataset = "ilpd"
    experiment = "rq3_ilpd"
    name_to_idx = {name: i for i, name in enumerate(names)}
    current_idx = tuple(name_to_idx[name] for name in SCHEMAS["ilpd"][1])
    val_by_fold = {fold_num: val_idx for fold_num, _, val_idx in folds}

    variants = ("ilpd_current_3_t05", "ilpd_mrmr_3_t05", "ilpd_current_3_target90", "ilpd_mrmr_3_target90")
    fold_metrics = {v: [] for v in variants}
    fold_extras = {v: {"threshold": [], "complete_rate": []} for v in variants}
    pooled_complete = {v: 0 for v in variants}
    oof_store = {v: ([], [], []) for v in variants}
    mrmr_selected_by_fold = []

    metric_out: list[tuple] = []
    prediction_out: list[tuple] = []
    detail_out: list[dict] = []

    for eval_fold in range(1, 6):
        cal_fold = (eval_fold % 5) + 1
        train_folds = [f for f in range(1, 6) if f not in (eval_fold, cal_fold)]
        train_idx = sorted(idx for f in train_folds for idx in val_by_fold[f])
        cal_idx = val_by_fold[cal_fold]
        eval_idx = val_by_fold[eval_fold]

        encoded, groups = encode(rows, train_idx, names, categories)
        x_train, x_cal, x_eval = encoded[train_idx], encoded[cal_idx], encoded[eval_idx]
        y_train, y_cal, y_eval = y[train_idx], y[cal_idx], y[eval_idx]

        disc_train = discretize_for_mrmr(rows, train_idx, names, categories)
        mrmr_idx = select_mrmr(disc_train, y_train, k=3)
        mrmr_selected_by_fold.append([names[k] for k in mrmr_idx])

        branch_results = {}
        for branch, triplet in (("current_3", current_idx), ("mrmr_3", mrmr_idx)):
            sel_cols = np.concatenate([groups[k] for k in triplet])
            model = new_model("logistic").fit(x_train[:, sel_cols], y_train)
            cal_scores = model.predict_proba(x_cal[:, sel_cols]).astype(float)
            eval_scores = model.predict_proba(x_eval[:, sel_cols]).astype(float)
            thr = select_sensitivity_threshold(y_cal, cal_scores, target_recall)
            comp_n, comp_rate = count_complete_cases(rows, eval_idx, triplet)
            branch_results[branch] = (
                triplet,
                eval_scores,
                thr,
                comp_n,
                comp_rate,
            )

        eval_specs = (
            ("ilpd_current_3_t05", "current_3", THRESHOLD, None),
            ("ilpd_mrmr_3_t05", "mrmr_3", THRESHOLD, None),
            ("ilpd_current_3_target90", "current_3", branch_results["current_3"][2], target_recall),
            ("ilpd_mrmr_3_target90", "mrmr_3", branch_results["mrmr_3"][2], target_recall),
        )
        fold_split = f"cv_fold_{eval_fold}"
        for variant, branch, thr, tgt in eval_specs:
            triplet, eval_scores, _, comp_n, comp_rate = branch_results[branch]
            preds = (eval_scores >= thr).astype(int)
            m, _ = binary_metrics(y_eval, preds, eval_scores)
            fold_metrics[variant].append(m)
            fold_extras[variant]["threshold"].append(float(thr))
            fold_extras[variant]["complete_rate"].append(comp_rate)
            pooled_complete[variant] += comp_n
            oof_store[variant][0].extend(int(v) for v in y_eval)
            oof_store[variant][1].extend(int(v) for v in preds)
            oof_store[variant][2].extend(float(v) for v in eval_scores)

            metric_out.extend(
                metric_rows(
                    dataset,
                    variant,
                    fold_split,
                    len(eval_idx),
                    {k: (v, None) for k, v in m.items()}
                    | {
                        "coverage": (1.0, None),
                        "threshold": (float(thr), None),
                        "complete_cases": (comp_n, None),
                        "complete_rate": (comp_rate, None),
                    },
                    experiment=experiment,
                    subset="all",
                )
            )
            for pos, idx in enumerate(eval_idx):
                prediction_out.append(
                    (
                        dataset,
                        ids[idx],
                        "validation",
                        experiment,
                        variant,
                        int(y_eval[pos]),
                        int(preds[pos]),
                        float(eval_scores[pos]),
                        1,
                    )
                )
            detail_out.append(
                {
                    "dataset": dataset,
                    "experiment": experiment,
                    "variant": variant,
                    "fold": eval_fold,
                    "cal_fold": cal_fold,
                    "n_train": len(train_idx),
                    "n_val": len(eval_idx),
                    "selected_features": "|".join(names[k] for k in triplet),
                    "n_components": "",
                    "target_variance": "",
                    "achieved_variance": "",
                    "complete_cases": comp_n,
                    "complete_rate": comp_rate,
                    "threshold": float(thr),
                    "target_recall": "" if tgt is None else tgt,
                    "achieved_recall": m["recall"],
                    "roc_auc": m["roc_auc"],
                    "delta_roc_auc_vs_baseline": "",
                    "f1": m["f1"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "tn": m["tn"],
                    "n_covered": len(eval_idx),
                }
            )

    summary = {
        "target_recall": target_recall,
        "mrmr_selected_by_fold": mrmr_selected_by_fold,
        "variants": {},
    }
    for variant in variants:
        metric_out.extend(
            _emit_cv_and_oof_metrics(
                dataset,
                experiment,
                variant,
                len(ids),
                fold_metrics[variant],
                fold_extras[variant],
                {"complete_cases": pooled_complete[variant]},
                *oof_store[variant],
            )
        )
        oof_m, _ = binary_metrics(*oof_store[variant])
        summary["variants"][variant] = {
            "pooled": oof_m,
            "thresholds_by_fold": fold_extras[variant]["threshold"],
            "complete_cases": pooled_complete[variant],
            "complete_rate": pooled_complete[variant] / len(ids),
            "shortfall_vs_target": (
                None if not variant.endswith("target90") else target_recall - oof_m["recall"]
            ),
        }
    return metric_out, prediction_out, detail_out, summary


def render_pca_chart(pca_summaries: dict[str, dict], out_path: Path) -> None:
    """Render 4-panel (or N-panel) ROC-AUC vs PCA variance retention chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {
        "cleveland": "Tim mạch · Cleveland (n=242, 13 cột → 25 chiều)",
        "pima": "Tiểu đường · Pima (n=614, 8 cột → 8 chiều)",
        "ilpd": "Gan · ILPD (n=456, 10 cột → 11 chiều)",
        "ckd": "Thận · CKD (n=320, 24 cột → 48 chiều)",
    }
    datasets = [d for d in ALL_DATASETS if d in pca_summaries]
    if not datasets:
        return
    ncols = 2 if len(datasets) > 1 else 1
    nrows = math.ceil(len(datasets) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.8 * ncols, 4.6 * nrows), dpi=180)
    axes_list = np.atleast_1d(axes).ravel().tolist()

    x_pos = np.arange(len(PCA_VARIANCE_TARGETS))
    x_labels = [f"{int(round(t * 100))}%" for t in PCA_VARIANCE_TARGETS]

    for ax, ds in zip(axes_list, datasets):
        info = pca_summaries[ds]
        full_auc = info["variants"]["full_features"]["mean_roc_auc"]
        full_std = info["variants"]["full_features"]["std_roc_auc"]
        aucs = [info["variants"][f"pca_var_{int(round(t * 100))}"]["mean_roc_auc"] for t in PCA_VARIANCE_TARGETS]
        stds = [info["variants"][f"pca_var_{int(round(t * 100))}"]["std_roc_auc"] for t in PCA_VARIANCE_TARGETS]
        k_labels = []
        for t in PCA_VARIANCE_TARGETS:
            ks = info["variants"][f"pca_var_{int(round(t * 100))}"]["n_components_by_fold"]
            k_labels.append(f"k={ks[0]}" if min(ks) == max(ks) else f"k={min(ks)}–{max(ks)}")

        ax.axhline(
            full_auc,
            color="#d95f02",
            linestyle="--",
            linewidth=1.8,
            label=f"Đủ biến ({info['encoded_width']} chiều): {full_auc:.4f} ± {full_std:.4f}",
        )
        # Plot subtle individual fold AUCs for transparency alongside mean curve
        for xi, t in zip(x_pos, PCA_VARIANCE_TARGETS):
            fold_vals = info["variants"][f"pca_var_{int(round(t * 100))}"]["fold_roc_auc"]
            ax.scatter(
                np.full(len(fold_vals), xi),
                fold_vals,
                color="#6baed6",
                alpha=0.45,
                s=18,
                zorder=2,
            )
        yerr_low = [min(s, a) for a, s in zip(aucs, stds)]
        yerr_high = [min(s, 1.0 - a) for a, s in zip(aucs, stds)]
        ax.errorbar(
            x_pos,
            aucs,
            yerr=[yerr_low, yerr_high],
            fmt="-o",
            color="#1b6ca8",
            linewidth=2.0,
            markersize=6.5,
            capsize=4,
            zorder=3,
            label="PCA + Logistic (TB ± độ lệch chuẩn, chấm mờ = từng fold)",
        )
        all_fold_vals = [
            v
            for t in PCA_VARIANCE_TARGETS
            for v in info["variants"][f"pca_var_{int(round(t * 100))}"]["fold_roc_auc"]
        ]
        low_y = min(min(all_fold_vals), full_auc)
        high_y = max(max(all_fold_vals), full_auc)
        span = max(0.025, high_y - low_y)
        y_min = max(0.45, low_y - 0.14 * span)
        y_max = min(1.005, high_y + 0.24 * span) if high_y >= 0.99 else min(1.02, high_y + 0.22 * span)
        ax.set_ylim(y_min, y_max)
        ax.set_xlim(-0.38, len(PCA_VARIANCE_TARGETS) - 0.62)

        for xi, yi, kl in zip(x_pos, aucs, k_labels):
            offset_y = -28 if (ds == "ckd" and xi >= 2) else 10
            va = "top" if offset_y < 0 else "bottom"
            ax.annotate(
                f"{yi:.4f}\n({kl})",
                xy=(xi, yi),
                xytext=(0, offset_y),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=8.2,
                color="#123a5c",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92},
            )

        ax.set_title(titles.get(ds, ds), fontsize=10.8, fontweight="bold", pad=8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=9.5)
        ax.set_xlabel("Mức phương sai PCA yêu cầu", fontsize=9.2)
        ax.set_ylabel("ROC-AUC trung bình (5-fold CV)", fontsize=9.2)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    for ax in axes_list[len(datasets):]:
        ax.axis("off")

    fig.suptitle(
        "RQ1: ROC-AUC của Logistic theo mức phương sai PCA giữ lại so với dùng đủ biến (dữ liệu phát triển, seed 42)",
        fontsize=11.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_study(
    *,
    stage: str,
    datasets: tuple[str, ...],
    source_paths: dict[str, Path],
    output: Path,
    seed: int = DEFAULT_SEED,
    t06_dir: Path | None = None,
    t09_dir: Path | None = None,
    lock_path: Path | None = None,
    split_manifests: dict | None = None,
    command_str: str | None = None,
    overwrite: bool = False,
) -> dict:
    output = Path(output)
    if output.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output} (use --overwrite to replace)")
    splits = manifests() if split_manifests is None else split_manifests
    lock = read_json(ROOT / "manifests/t10_lock.json" if lock_path is None else lock_path)

    do_features = stage in ("features", "all")
    do_pca = stage in ("pca", "all")
    do_rules = stage in ("rules", "all")

    code_files = [
        ROOT / "scripts/feature_study.py",
        ROOT / "medical_expert/ml/algorithms.py",
        ROOT / "medical_expert/ml/runtime.py",
        ROOT / "medical_expert/ml/metrics.py",
        ROOT / "medical_expert/expert/fusion.py",
        ROOT / "medical_expert/expert/fuzzy.py",
        ROOT / "manifests/t10_lock.json",
    ]

    metadata: dict = {
        "run_id": output.name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "datasets_requested": list(datasets),
        "seed": seed,
        "command": command_str or " ".join(shlex.quote(a) for a in sys.argv),
        "model_configs": CONFIG,
        "rq2_rq1_model": {"variant": "logistic", **CONFIG["logistic"]},
        "encoding_rule": "median (numeric) / mode (categorical), centered, unit total variance per raw variable on train",
        "mrmr_rule": "greedy MID: I(Xj; y) - mean I(Xj; Xs), empirical frequency table in bits (log2), numeric quartiles [25%, 50%, 75%] deduplicated via right-closed bins on imputed train",
        "recon_rule": "all C(p,3) raw triplets, rank<=3 linear decoder minimizing training SSE, tie-break by schema order",
        "pca_variance_targets": list(PCA_VARIANCE_TARGETS),
        "rq3_fusion_rule": {
            "source": "manifests/t10_lock.json",
            "fuzzy_mode": lock["fuzzy_mode"],
            "formula": "C_rule = 1 - prod(1 - c_i); C_new = C_rule + p * (1 - C_rule); ml if no target rule matches",
            "cleveland_pima_target_recall": 0.75,
            "ilpd_target_recall": 0.90,
            "rotation": "eval=fold f, cal=fold (f%5)+1, train=remaining 3 folds; threshold=pos_scores_desc[ceil(target*n_pos)-1]; predict score >= threshold",
        },
        "source_sha256": {},
        "label_sources": {},
        "code_sha256": {
            str(p.relative_to(ROOT)): sha256_file(p) for p in code_files if p.exists()
        },
        "results": {
            "rq2_features": {},
            "rq1_pca": {},
            "rq3_rules": {},
            "rq3_ilpd": {},
        },
    }

    if do_rules:
        if t09_dir is not None:
            metadata["historical_t09"] = reproduce_t09_milestone(t09_dir)
        if t06_dir is not None:
            metadata["historical_t06_ilpd"] = reproduce_t06_ilpd_milestone(t06_dir)

    all_metrics: list[tuple] = []
    all_predictions: list[tuple] = []
    all_details: list[dict] = []

    for ds in datasets:
        split = splits[ds]
        if split["seed"] != seed:
            raise ValueError(f"{ds}: manifest seed {split['seed']} != requested seed {seed}")
        ids, raw_rows, y, names, categories, label_source = load_development_dataset(
            source_paths[ds], ds, split, t06_dir=t06_dir
        )
        folds = validate_folds(split, ids)
        metadata["source_sha256"][ds] = split["source_sha256"]
        metadata["label_sources"][ds] = label_source

        if do_features:
            m, p, d, s = run_rq2_features(ds, ids, raw_rows, y, names, categories, folds)
            all_metrics.extend(m)
            all_predictions.extend(p)
            all_details.extend(d)
            metadata["results"]["rq2_features"][ds] = s

        if do_pca:
            m, p, d, s = run_rq1_pca(ds, ids, raw_rows, y, names, categories, folds)
            all_metrics.extend(m)
            all_predictions.extend(p)
            all_details.extend(d)
            metadata["results"]["rq1_pca"][ds] = s

        if do_rules and ds in ("cleveland", "pima"):
            m, p, d, s = run_rq3_rules(ds, ids, raw_rows, y, names, folds, lock, target_recall=0.75)
            all_metrics.extend(m)
            all_predictions.extend(p)
            all_details.extend(d)
            metadata["results"]["rq3_rules"][ds] = s

        if do_rules and ds == "ilpd":
            m, p, d, s = run_rq3_ilpd(ids, raw_rows, y, names, categories, folds, target_recall=0.90)
            all_metrics.extend(m)
            all_predictions.extend(p)
            all_details.extend(d)
            metadata["results"]["rq3_ilpd"] = s

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".feature-study-", dir=output.parent))
    try:
        write_csv(temp / "metrics.csv", METRIC_FIELDS, all_metrics)
        write_csv(temp / "predictions.csv", PREDICTION_FIELDS, all_predictions)
        with (temp / "fold_details.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FOLD_DETAIL_FIELDS)
            writer.writeheader()
            writer.writerows(all_details)
        if do_pca and metadata["results"]["rq1_pca"]:
            chart_path = temp / "pca_roc_auc.png"
            render_pca_chart(metadata["results"]["rq1_pca"], chart_path)
            metadata["pca_chart"] = chart_path.name
        write_json(temp / "metadata.json", metadata)
        if output.exists() and overwrite:
            shutil.rmtree(output)
        temp.rename(output)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("features", "pca", "rules", "all"), default="all")
    parser.add_argument("--dataset", choices=("all", *ALL_DATASETS), default="all")
    parser.add_argument("--data-dir", type=Path, default=None)
    for ds in ALL_DATASETS:
        parser.add_argument(f"--{ds}", type=Path, default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--t06-dir", type=Path, default=ROOT / "results/t06-cv-seed42")
    parser.add_argument("--t09-dir", type=Path, default=ROOT / "results/t09-validation-seed42")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    data_dir = args.data_dir
    if data_dir is None:
        env_dir = os.environ.get("MEDICAL_DATA_DIR")
        data_dir = Path(env_dir) if env_dir else ROOT / "data"

    datasets = ALL_DATASETS if args.dataset == "all" else (args.dataset,)
    source_paths = {
        ds: getattr(args, ds) or (data_dir / SOURCE_FILES[ds]) for ds in datasets
    }
    try:
        meta = run_study(
            stage=args.stage,
            datasets=datasets,
            source_paths=source_paths,
            output=args.output,
            seed=args.seed,
            t06_dir=args.t06_dir,
            t09_dir=args.t09_dir,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Completed stage={args.stage} datasets={','.join(datasets)} -> {args.output}")
    if "rq2_features" in meta["results"] and "pima" in meta["results"]["rq2_features"]:
        comp = meta["results"]["rq2_features"]["pima"]["complete_cases_dev"]
        print(
            f"Pima complete cases: current_3={comp['current_3']['count']}/614 "
            f"({comp['current_3']['rate']:.2%}), pima_insulin_3={comp['pima_insulin_3']['count']}/614 "
            f"({comp['pima_insulin_3']['rate']:.2%})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
