"""Run the locked V2-04 Cleveland A/B CV experiment (3 features vs 4 features with thalach)."""

import argparse
import csv
import json
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean

import numpy as np

from medical_expert.data.loaders import load_cleveland, load_cleveland_v2
from medical_expert.data.pipeline import DEFAULT_SEED, prepare_fold
from medical_expert.ml.metrics import aggregate_metrics, binary_metrics
from medical_expert.ml.runtime import CONFIG, NAMES, new_model


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ID = "v2-cleveland-ab-seed42"
DEFAULT_METADATA_MANIFEST = ROOT / "manifests/t03_dataset_metadata.json"
DEFAULT_SPLIT_MANIFEST = ROOT / "manifests/t04_split_manifest.json"
DEFAULT_T10_LOCK = ROOT / "manifests/t10_lock.json"
DEFAULT_T06_METRICS = ROOT / "results/t06-cv-seed42/metrics.csv"
DEFAULT_RESULTS_DIR = ROOT / "results"
DEFAULT_ARTIFACTS_DIR = ROOT / "docs/v2/artifacts"

DATASET = "cleveland"
CANONICAL_SOURCE_FILE = "processed.cleveland.data"
EXPERIMENT_NAME = "ml"
MODEL_VARIANT = "gaussian_nb"
THRESHOLD = 0.5
T06_TOLERANCE = 1e-12
RECOMPUTE_TOLERANCE = 1e-12

VARIANT_A = "cleveland_a_3f"
VARIANT_B = "cleveland_b_4f"
VARIANTS = (VARIANT_A, VARIANT_B)
FEATURES_A = ("age", "bp", "chol")
FEATURES_B = ("age", "bp", "chol", "thalach")

METRIC_FIELDS = (
    "dataset",
    "experiment",
    "variant",
    "split",
    "subset",
    "n",
    "metric",
    "value",
    "std",
)
PREDICTION_FIELDS = (
    "dataset",
    "sample_id",
    "split",
    "experiment",
    "variant",
    "y_true",
    "y_pred",
    "score",
    "covered",
)
FOLD_TABLE_FIELDS = (
    "fold",
    "split",
    "n_val",
    "f1_a",
    "f1_b",
    "delta_f1",
    "recall_a",
    "recall_b",
    "delta_recall",
    "fp_a",
    "fp_b",
    "fn_a",
    "fn_b",
    "tp_a",
    "tp_b",
    "tn_a",
    "tn_b",
)
SCALAR_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")
COUNT_METRICS = ("fn", "fp", "tn", "tp")


def _sha256_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _read_json_object(path, label):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return data


def _write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _manifest_ref(path):
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.name


def _require_id_list(value, context):
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"{context} must be a list of non-empty string IDs")
    return value


def _check_csv_row(row, context):
    if None in row or any(value is None for value in row.values()):
        raise ValueError(f"{context}: CSV row column count does not match header")


def _parse_finite_float(raw, context):
    value = float(raw)
    if not isfinite(value):
        raise ValueError(f"{context}: expected finite float, got {raw!r}")
    return value


def _population_mean_std(values):
    if not values:
        return None, None
    mean = fmean(values)
    std = sqrt(fmean((value - mean) ** 2 for value in values))
    return mean, std


def verify_source_and_manifests(
    meta_a,
    meta_b,
    t03_manifest,
    t04_manifest,
    t10_lock,
    *,
    split_manifest_path,
    seed=DEFAULT_SEED,
    require_verified_release=True,
):
    """Cross-check Cleveland SHA-256 and locked config across loader, T03, T04, and T10 lock."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    actual_a = meta_a["source"]["sha256"]
    actual_b = meta_b["source"]["sha256"]
    if actual_a != actual_b:
        raise ValueError(f"cleveland: source SHA-256 changed between V1 and V2 loads ({actual_a} != {actual_b})")
    actual = actual_a
    release_expected = meta_a["source"]["verified_sha256"]

    if require_verified_release and not meta_a["source"]["matches_verified_release"]:
        raise ValueError(
            f"cleveland: source SHA-256 {actual} does not match verified release ({release_expected})"
        )

    if DATASET not in t03_manifest or not isinstance(t03_manifest[DATASET], dict):
        raise ValueError("cleveland: missing entry in T03 metadata manifest")
    t03_entry = t03_manifest[DATASET]
    if "dataset" in t03_entry and t03_entry["dataset"] != DATASET:
        raise ValueError(f"cleveland: T03 metadata dataset mismatch ({t03_entry['dataset']})")
    t03_source = t03_entry.get("source")
    if not isinstance(t03_source, dict) or not isinstance(t03_source.get("sha256"), str) or not t03_source["sha256"]:
        raise ValueError("cleveland: T03 metadata manifest missing string source.sha256")
    t03_sha = t03_source["sha256"]
    t03_verified_sha = t03_source.get("verified_sha256", t03_sha)
    if not isinstance(t03_verified_sha, str) or not t03_verified_sha:
        raise ValueError("cleveland: T03 metadata manifest has invalid source.verified_sha256")
    if actual != t03_sha or actual != t03_verified_sha:
        raise ValueError(
            f"cleveland: source SHA-256 {actual} does not match T03 metadata manifest "
            f"(sha256={t03_sha}, verified_sha256={t03_verified_sha})"
        )

    if DATASET not in t04_manifest or not isinstance(t04_manifest[DATASET], dict):
        raise ValueError("cleveland: missing entry in T04 split manifest")
    t04_entry = t04_manifest[DATASET]
    t04_sha = t04_entry.get("source_sha256")
    if not isinstance(t04_sha, str) or not t04_sha:
        raise ValueError("cleveland: T04 split manifest missing string source_sha256")
    if actual != t04_sha:
        raise ValueError(f"cleveland: source SHA-256 {actual} does not match T04 split manifest ({t04_sha})")

    t10_sources = t10_lock.get("source_sha256")
    if not isinstance(t10_sources, dict) or not isinstance(t10_sources.get(DATASET), str) or not t10_sources[DATASET]:
        raise ValueError("cleveland: T10 lock missing string source_sha256.cleveland")
    t10_sha = t10_sources[DATASET]
    if actual != t10_sha:
        raise ValueError(f"cleveland: source SHA-256 {actual} does not match T10 lock ({t10_sha})")

    t10_seed = t10_lock.get("seed")
    if isinstance(t10_seed, bool) or not isinstance(t10_seed, int) or t10_seed != seed:
        raise ValueError(f"cleveland: seed {seed} does not match T10 lock seed ({t10_seed!r})")
    t10_threshold = t10_lock.get("threshold")
    if (
        isinstance(t10_threshold, bool)
        or not isinstance(t10_threshold, (int, float))
        or not isfinite(t10_threshold)
        or t10_threshold != THRESHOLD
    ):
        raise ValueError(f"cleveland: T10 lock threshold {t10_threshold!r} != {THRESHOLD}")
    selected = t10_lock.get("selected")
    if not isinstance(selected, dict) or selected.get(DATASET) != MODEL_VARIANT:
        raise ValueError(
            f"cleveland: T10 lock selected model {None if not isinstance(selected, dict) else selected.get(DATASET)} "
            f"!= {MODEL_VARIANT}"
        )
    t10_model_configs = t10_lock.get("model_configs")
    if not isinstance(t10_model_configs, dict) or t10_model_configs.get(MODEL_VARIANT) != CONFIG[MODEL_VARIANT]:
        raise ValueError("cleveland: T10 lock gaussian_nb model_configs differs from runtime CONFIG")
    t10_feature_schema = t10_lock.get("feature_schema")
    if (
        not isinstance(t10_feature_schema, dict)
        or not isinstance(t10_feature_schema.get(DATASET), dict)
        or tuple(t10_feature_schema[DATASET].keys()) != FEATURES_A
    ):
        raise ValueError("cleveland: T10 lock feature_schema does not match Variant A feature order")

    split_manifest_sha = _sha256_file(split_manifest_path)
    method_sha = t10_lock.get("method_sha256")
    if not isinstance(method_sha, dict):
        raise ValueError("cleveland: T10 lock missing method_sha256 object")
    split_sha_keys = [
        key for key in ("manifests/t04_split_manifest.json", "docs/t04_split_manifest.json") if key in method_sha
    ]
    if not split_sha_keys:
        raise ValueError("cleveland: T10 lock method_sha256 missing T04 split manifest SHA-256 entry")
    t10_split_ref_sha = None
    for key in split_sha_keys:
        candidate = method_sha[key]
        if not isinstance(candidate, str) or candidate != split_manifest_sha:
            raise ValueError(
                f"cleveland: T04 split manifest SHA-256 {split_manifest_sha} does not match "
                f"T10 lock {key} ({candidate!r})"
            )
        t10_split_ref_sha = candidate

    return {
        "sha256": actual,
        "verified_release_sha256": release_expected,
        "t03_metadata_sha256": t03_sha,
        "t04_split_manifest_sha256": t04_sha,
        "t10_lock_sha256": t10_sha,
        "matches_verified_release": bool(meta_a["source"]["matches_verified_release"]),
        "matches_t03_metadata": actual == t03_sha and actual == t03_verified_sha,
        "matches_t04_split_manifest": actual == t04_sha,
        "matches_t10_lock": actual == t10_sha,
        "split_manifest_sha256": split_manifest_sha,
        "t10_lock_split_manifest_sha256": t10_split_ref_sha,
    }


def validate_cleveland_split(samples_a, samples_b, meta_a, meta_b, split_entry, *, seed=DEFAULT_SEED):
    """Validate Cleveland schemas, ID alignment, and 5-fold split without inspecting holdout values."""
    if not isinstance(split_entry, dict):
        raise ValueError("cleveland: split manifest entry must be a JSON object")
    if tuple(meta_a["feature_order"]) != FEATURES_A:
        raise ValueError(f"cleveland: Variant A feature order {meta_a['feature_order']} != {list(FEATURES_A)}")
    if tuple(meta_b["feature_order"]) != FEATURES_B:
        raise ValueError(f"cleveland: Variant B feature order {meta_b['feature_order']} != {list(FEATURES_B)}")
    if meta_b["feature_order"][:-1] != meta_a["feature_order"]:
        raise ValueError("cleveland: Variant B must extend Variant A by exactly one trailing feature")

    if split_entry.get("dataset") != DATASET:
        raise ValueError(f"cleveland: split manifest dataset mismatch ({split_entry.get('dataset')})")
    manifest_features = split_entry.get("feature_order")
    if not isinstance(manifest_features, list) or tuple(manifest_features) != FEATURES_A:
        raise ValueError(
            f"cleveland: split manifest feature_order {manifest_features!r} != {list(FEATURES_A)}"
        )
    split_seed = split_entry.get("seed")
    if isinstance(split_seed, bool) or not isinstance(split_seed, int) or split_seed != seed:
        raise ValueError(f"cleveland: split manifest seed {split_seed!r} != {seed}")

    ids_a = [sample.sample_id for sample in samples_a]
    ids_b = [sample.sample_id for sample in samples_b]
    if ids_a != ids_b:
        raise ValueError("cleveland: V1 and V2 loaders produced different sample_id sequences")
    id_set = set(ids_a)
    if len(ids_a) != len(id_set):
        raise ValueError("cleveland: duplicate sample IDs in loaded source")

    train_ids = _require_id_list(split_entry.get("train_ids"), "cleveland: train_ids")
    test_ids = _require_id_list(split_entry.get("test_ids"), "cleveland: test_ids")
    if not train_ids:
        raise ValueError("cleveland: train_ids must be non-empty")
    train_set = set(train_ids)
    test_set = set(test_ids)
    if len(train_set) != len(train_ids) or len(test_set) != len(test_ids):
        raise ValueError("cleveland: duplicate IDs found in split manifest")
    if train_set & test_set:
        raise ValueError("cleveland: train_ids and test_ids overlap in split manifest")
    if (train_set | test_set) != id_set:
        raise ValueError("cleveland: split manifest IDs do not partition loaded source")

    folds = split_entry.get("folds")
    if (
        not isinstance(folds, list)
        or not all(isinstance(fold, dict) for fold in folds)
        or not all(
            isinstance(fold.get("fold"), int) and not isinstance(fold.get("fold"), bool)
            for fold in folds
        )
        or [fold.get("fold") for fold in folds] != list(range(1, 6))
    ):
        raise ValueError("cleveland: expected five CV folds numbered 1..5 in split manifest")

    validation_counts = Counter()
    for fold in folds:
        fold_num = fold["fold"]
        fold_train = _require_id_list(fold.get("train_ids"), f"cleveland: fold {fold_num} train_ids")
        fold_val = _require_id_list(fold.get("validation_ids"), f"cleveland: fold {fold_num} validation_ids")
        fold_train_set = set(fold_train)
        fold_val_set = set(fold_val)
        if (
            len(fold_train_set) != len(fold_train)
            or len(fold_val_set) != len(fold_val)
            or fold_train_set & fold_val_set
            or (fold_train_set | fold_val_set) & test_set
            or (fold_train_set | fold_val_set) != train_set
        ):
            raise ValueError(f"cleveland: fold {fold_num} does not cleanly partition train_ids")
        validation_counts.update(fold_val)
    if validation_counts != dict.fromkeys(train_set, 1):
        raise ValueError("cleveland: CV folds must cover every train ID exactly once")

    # Restrict strictly to train_ids before inspecting any feature values or labels.
    by_id_a = {sample.sample_id: sample for sample in samples_a}
    by_id_b = {sample.sample_id: sample for sample in samples_b}
    train_a = [by_id_a[sid] for sid in train_ids]
    train_b = [by_id_b[sid] for sid in train_ids]
    for sample_a, sample_b in zip(train_a, train_b, strict=True):
        if sample_a.y != sample_b.y:
            raise ValueError(f"cleveland: train label mismatch between V1 and V2 loaders for {sample_a.sample_id}")
        if sample_a.features != {key: sample_b.features[key] for key in FEATURES_A}:
            raise ValueError(
                f"cleveland: Variant A and Variant B base features differ on train sample {sample_a.sample_id}"
            )
    return train_a, train_b


def load_t06_cleveland_baseline(t06_metrics_path):
    """Read Cleveland Gaussian NB per-fold and aggregate CV F1 baseline from T06 metrics.csv."""
    if t06_metrics_path is None:
        raise ValueError("t06_metrics_path is required for T06 baseline verification")
    path = Path(t06_metrics_path)
    fold_f1 = {}
    fold_n = {}
    cv_mean_f1 = None
    cv_std_f1 = None
    cv_n = None

    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != METRIC_FIELDS:
            raise ValueError(f"T06 metrics CSV header mismatch in {path}: {reader.fieldnames}")
        for row_num, row in enumerate(reader, 2):
            _check_csv_row(row, f"T06 metrics CSV line {row_num}")
            if (
                row["dataset"] != DATASET
                or row["experiment"] != EXPERIMENT_NAME
                or row["variant"] != MODEL_VARIANT
                or row["subset"] != "all"
                or row["metric"] != "f1"
            ):
                continue
            split = row["split"]
            raw_value = row["value"].strip()
            raw_std = row["std"].strip()
            n_val = int(row["n"].strip())
            if n_val <= 0:
                raise ValueError(f"T06 metrics CSV has non-positive n for {split}: {n_val}")
            if split in {f"cv_fold_{i}" for i in range(1, 6)}:
                if split in fold_f1:
                    raise ValueError(f"T06 metrics CSV has duplicate row for {split} f1")
                if not raw_value:
                    raise ValueError(f"T06 metrics CSV has empty f1 for {split}")
                fold_f1[split] = _parse_finite_float(raw_value, f"T06 metrics CSV {split} f1")
                fold_n[split] = n_val
            elif split == "cv":
                if cv_mean_f1 is not None:
                    raise ValueError("T06 metrics CSV has duplicate aggregate cv f1 row")
                if not raw_value or not raw_std:
                    raise ValueError("T06 metrics CSV missing aggregate cv f1 value or std")
                cv_mean_f1 = _parse_finite_float(raw_value, "T06 metrics CSV cv f1 value")
                cv_std_f1 = _parse_finite_float(raw_std, "T06 metrics CSV cv f1 std")
                cv_n = n_val

    missing_folds = [f"cv_fold_{i}" for i in range(1, 6) if f"cv_fold_{i}" not in fold_f1]
    if missing_folds:
        raise ValueError(f"T06 metrics CSV missing Cleveland gaussian_nb folds: {', '.join(missing_folds)}")
    if cv_mean_f1 is None or cv_std_f1 is None:
        raise ValueError("T06 metrics CSV missing Cleveland gaussian_nb aggregate cv f1 row")

    return {
        "folds": {f"cv_fold_{i}": fold_f1[f"cv_fold_{i}"] for i in range(1, 6)},
        "fold_n": {f"cv_fold_{i}": fold_n[f"cv_fold_{i}"] for i in range(1, 6)},
        "cv_n": cv_n,
        "mean_f1": cv_mean_f1,
        "std_f1": cv_std_f1,
    }


def verify_t06_baseline(fold_metrics_a, summary_a, t06_metrics_path, *, tolerance=T06_TOLERANCE):
    """Gate Variant A against T06 Cleveland Gaussian NB fold F1s, mean F1, and std F1."""
    expected = load_t06_cleveland_baseline(t06_metrics_path)
    fold_checks = {}
    max_diff = 0.0
    mismatches = []
    total_n = 0

    for fold_num, metrics in enumerate(fold_metrics_a, 1):
        split = f"cv_fold_{fold_num}"
        actual_n = metrics["tp"] + metrics["fp"] + metrics["fn"] + metrics["tn"]
        total_n += actual_n
        expected_n = expected["fold_n"][split]
        if actual_n != expected_n:
            mismatches.append(f"{split}: actual n={actual_n} vs T06 n={expected_n}")
        actual_f1 = metrics["f1"]
        expected_f1 = expected["folds"][split]
        if actual_f1 is None or not isfinite(actual_f1):
            mismatches.append(f"{split}: actual F1 is {actual_f1!r} (expected {expected_f1})")
            continue
        diff = abs(actual_f1 - expected_f1)
        if not isfinite(diff):
            mismatches.append(f"{split}: non-finite diff against T06")
            continue
        max_diff = max(max_diff, diff)
        fold_checks[split] = {
            "expected_f1": expected_f1,
            "actual_f1": actual_f1,
            "abs_diff": diff,
            "within_tolerance": diff <= tolerance,
        }
        if diff > tolerance:
            mismatches.append(
                f"{split}: actual F1={actual_f1:.16g} vs T06={expected_f1:.16g} (|diff|={diff:.3e} > {tolerance:.1e})"
            )

    if total_n != expected["cv_n"]:
        mismatches.append(f"cv n: actual n={total_n} vs T06 n={expected['cv_n']}")

    actual_mean, actual_std = summary_a["f1"]
    if actual_mean is None or actual_std is None or not isfinite(actual_mean) or not isfinite(actual_std):
        mismatches.append(f"cv aggregate: actual mean/std F1 is ({actual_mean!r}, {actual_std!r})")
        diff_mean = None
        diff_std = None
    else:
        diff_mean = abs(actual_mean - expected["mean_f1"])
        diff_std = abs(actual_std - expected["std_f1"])
        if not isfinite(diff_mean) or not isfinite(diff_std):
            mismatches.append("cv aggregate: non-finite diff against T06")
        else:
            max_diff = max(max_diff, diff_mean, diff_std)
            if diff_mean > tolerance:
                mismatches.append(
                    f"cv mean: actual F1={actual_mean:.16g} vs T06={expected['mean_f1']:.16g} "
                    f"(|diff|={diff_mean:.3e} > {tolerance:.1e})"
                )
            if diff_std > tolerance:
                mismatches.append(
                    f"cv std: actual std={actual_std:.16g} vs T06={expected['std_f1']:.16g} "
                    f"(|diff|={diff_std:.3e} > {tolerance:.1e})"
                )

    if mismatches:
        raise ValueError(
            "Variant A (cleveland_a_3f) failed T06 baseline verification gate: " + "; ".join(mismatches)
        )

    return {
        "reference_file": _manifest_ref(t06_metrics_path),
        "reference_sha256": _sha256_file(t06_metrics_path),
        "tolerance": tolerance,
        "passed": True,
        "expected_mean_f1": expected["mean_f1"],
        "actual_mean_f1": actual_mean,
        "abs_diff_mean_f1": diff_mean,
        "expected_std_f1": expected["std_f1"],
        "actual_std_f1": actual_std,
        "abs_diff_std_f1": diff_std,
        "max_abs_diff": max_diff,
        "folds": fold_checks,
    }


def _metric_rows(variant, split, n, metrics):
    for key, (value, std) in metrics.items():
        yield (DATASET, EXPERIMENT_NAME, variant, split, "all", n, key, value, std)


def _pooled_summary(fold_metrics):
    tp = sum(m["tp"] for m in fold_metrics)
    fp = sum(m["fp"] for m in fold_metrics)
    fn = sum(m["fn"] for m in fold_metrics)
    tn = sum(m["tn"] for m in fold_metrics)
    n = tp + fp + fn + tn
    positives = tp + fn
    negatives = tn + fp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": n,
        "positives": positives,
        "negatives": negatives,
        "accuracy": (tp + tn) / n if n else None,
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "recall": tp / positives if positives else None,
        "f1": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
    }


def _variant_summary(summary_stats, fold_metrics):
    return {
        "f1_mean": summary_stats["f1"][0],
        "f1_std": summary_stats["f1"][1],
        "recall_mean": summary_stats["recall"][0],
        "recall_std": summary_stats["recall"][1],
        "precision_mean": summary_stats["precision"][0],
        "precision_std": summary_stats["precision"][1],
        "accuracy_mean": summary_stats["accuracy"][0],
        "accuracy_std": summary_stats["accuracy"][1],
        "roc_auc_mean": summary_stats["roc_auc"][0],
        "roc_auc_std": summary_stats["roc_auc"][1],
        "pooled": _pooled_summary(fold_metrics),
    }


def _build_conclusion(variant_a_stats, variant_b_stats, comparison, n_train, *, total_folds=5):
    f1_a = variant_a_stats["f1_mean"]
    std_a = variant_a_stats["f1_std"]
    f1_b = variant_b_stats["f1_mean"]
    std_b = variant_b_stats["f1_std"]
    delta_f1 = comparison["mean_delta_f1"]
    rec_a = variant_a_stats["recall_mean"]
    rec_b = variant_b_stats["recall_mean"]
    pooled_a = variant_a_stats["pooled"]
    pooled_b = variant_b_stats["pooled"]
    wins = comparison["fold_outcomes"]["b_wins"]
    losses = comparison["fold_outcomes"]["b_losses"]
    ties = comparison["fold_outcomes"]["ties"]
    defined_folds = wins + losses + ties
    n_folds = max(total_folds, defined_folds)

    def _wlt_en(w, l, t):
        w_lbl = "win" if w == 1 else "wins"
        l_lbl = "loss" if l == 1 else "losses"
        t_lbl = "tie" if t == 1 else "ties"
        return f"{w} {w_lbl}, {l} {l_lbl}, {t} {t_lbl}"

    wlt_en = _wlt_en(wins, losses, ties)
    if delta_f1 is None or defined_folds == 0:
        direction = "undefined"
        consistency_vi = "Không đủ giá trị F1 xác định trên tất cả các fold để kết luận."
        consistency_en = "Insufficient defined fold F1 values to draw a conclusion."
    elif delta_f1 > 0 and wins == n_folds:
        direction = "consistent_improvement"
        consistency_vi = (
            f"Cấu hình B tăng F1 đều trên cả {n_folds}/{n_folds} fold (thắng {wins}, thua {losses}, hòa {ties})."
        )
        consistency_en = f"Variant B improved F1 across all {n_folds}/{n_folds} folds ({wlt_en})."
    elif delta_f1 > 0 and losses > 0:
        direction = "mixed_improvement"
        if std_a is None or std_b is None:
            std_phrase_vi = ""
            std_phrase_en = ""
        else:
            if std_b > std_a:
                std_phrase_vi = f"; độ lệch chuẩn F1 tăng từ {std_a:.4f} lên {std_b:.4f}"
            elif std_b < std_a:
                std_phrase_vi = f"; độ lệch chuẩn F1 giảm từ {std_a:.4f} xuống {std_b:.4f}"
            else:
                std_phrase_vi = f"; độ lệch chuẩn F1 giữ nguyên ở {std_b:.4f}"
            std_phrase_en = f"; F1 std moved from {std_a:.4f} to {std_b:.4f}"
        consistency_vi = (
            f"F1 trung bình tăng {delta_f1:+.4f}, nhưng hiệu quả không nhất quán giữa các fold "
            f"(B tăng trên {wins} fold, giảm trên {losses} fold, hòa {ties} fold{std_phrase_vi}, "
            f"mức chênh lệch từng fold dao động từ "
            f"{comparison['min_delta_f1']:+.4f} đến {comparison['max_delta_f1']:+.4f})."
        )
        consistency_en = (
            f"Mean F1 increased by {delta_f1:+.4f}, but fold-level behavior was mixed "
            f"({wlt_en}{std_phrase_en}, "
            f"fold deltas ranged from {comparison['min_delta_f1']:+.4f} to {comparison['max_delta_f1']:+.4f})."
        )
    elif delta_f1 > 0:
        direction = "partial_improvement_with_ties"
        consistency_vi = (
            f"F1 trung bình tăng {delta_f1:+.4f} với {wins} fold tăng, {losses} fold giảm, {ties} fold hòa."
        )
        consistency_en = f"Mean F1 increased by {delta_f1:+.4f} ({wlt_en})."
    elif delta_f1 < 0 and losses == n_folds:
        direction = "consistent_degradation"
        consistency_vi = (
            f"Cấu hình B giảm F1 trên cả {n_folds}/{n_folds} fold (thắng {wins}, thua {losses}, hòa {ties})."
        )
        consistency_en = f"Variant B decreased F1 across all {n_folds}/{n_folds} folds ({wlt_en})."
    elif delta_f1 < 0 and wins > 0:
        direction = "mixed_degradation"
        consistency_vi = (
            f"F1 trung bình giảm {delta_f1:+.4f} với kết quả trái chiều giữa các fold "
            f"(B tăng trên {wins} fold, giảm trên {losses} fold, hòa {ties} fold)."
        )
        consistency_en = f"Mean F1 decreased by {delta_f1:+.4f} with mixed fold behavior ({wlt_en})."
    elif delta_f1 < 0:
        direction = "partial_degradation_with_ties"
        consistency_vi = (
            f"F1 trung bình giảm {delta_f1:+.4f} với {wins} fold tăng, {losses} fold giảm, {ties} fold hòa."
        )
        consistency_en = f"Mean F1 decreased by {delta_f1:+.4f} ({wlt_en})."
    elif wins == 0 and losses == 0 and ties == n_folds:
        direction = "no_change"
        consistency_vi = f"F1 không thay đổi trên cả {n_folds} fold ({ties} fold hòa)."
        consistency_en = f"F1 was unchanged across all {n_folds} folds ({wlt_en})."
    else:
        direction = "mixed_neutral"
        consistency_vi = (
            f"F1 trung bình không đổi ({delta_f1:+.4f}) do các fold bù trừ nhau "
            f"({wins} tăng, {losses} giảm, {ties} hòa)."
        )
        consistency_en = f"Mean F1 was unchanged ({delta_f1:+.4f}) with opposing fold changes ({wlt_en})."

    fp_delta = pooled_b["fp"] - pooled_a["fp"]
    fn_delta = pooled_b["fn"] - pooled_a["fn"]
    tp_delta = pooled_b["tp"] - pooled_a["tp"]

    availability_constraint = (
        "Chỉ số thalach (nhịp tim tối đa đạt được trong nghiệm pháp gắng sức) đòi hỏi người dùng phải có "
        "kết quả nghiệm pháp gắng sức, không sẵn có trên phiếu khám thường quy như tuổi, huyết áp lúc nghỉ "
        "và cholesterol toàn phần."
    )
    scope_limitation = (
        f"Kết luận chỉ áp dụng cho đánh giá phát triển trên 5-fold CV của {n_train} ca train Cleveland "
        "(seed 42); tập holdout T10 không được sử dụng. Bằng chứng train/CV chưa đủ để đưa cấu hình 4 đặc trưng "
        "vào luồng suy luận website nếu chưa có vòng đánh giá độc lập."
    )

    f1_a_txt = "N/A" if f1_a is None else f"{f1_a:.4f} ± {std_a:.4f}"
    f1_b_txt = "N/A" if f1_b is None else f"{f1_b:.4f} ± {std_b:.4f}"
    rec_a_txt = "N/A" if rec_a is None else f"{rec_a:.4f}"
    rec_b_txt = "N/A" if rec_b is None else f"{rec_b:.4f}"
    delta_txt = "N/A" if delta_f1 is None else f"{delta_f1:+.4f}"

    summary_vi = (
        f"Trên 5-fold CV của {n_train} mẫu train Cleveland (Gaussian NB, ngưỡng ≥ 0,5): "
        f"A (3 đặc trưng) đạt F1 {f1_a_txt}, recall trung bình {rec_a_txt} "
        f"(ngoài fold: TP={pooled_a['tp']}, FP={pooled_a['fp']}, FN={pooled_a['fn']}, TN={pooled_a['tn']}); "
        f"B (thêm thalach) đạt F1 {f1_b_txt}, recall trung bình {rec_b_txt} "
        f"(ngoài fold: TP={pooled_b['tp']}, FP={pooled_b['fp']}, FN={pooled_b['fn']}, TN={pooled_b['tn']}); "
        f"chênh lệch ghép cặp B − A là {delta_txt} (TP {tp_delta:+d}, FN {fn_delta:+d}, FP {fp_delta:+d}). "
        f"{consistency_vi} {availability_constraint} {scope_limitation}"
    )
    summary_en = (
        f"Across 5-fold CV on {n_train} Cleveland train samples (Gaussian NB, threshold >= 0.5): "
        f"Variant A (3 features) achieved F1 {f1_a_txt}, mean recall {rec_a_txt} "
        f"(pooled OOF: TP={pooled_a['tp']}, FP={pooled_a['fp']}, FN={pooled_a['fn']}, TN={pooled_a['tn']}); "
        f"Variant B (+thalach) achieved F1 {f1_b_txt}, mean recall {rec_b_txt} "
        f"(pooled OOF: TP={pooled_b['tp']}, FP={pooled_b['fp']}, FN={pooled_b['fn']}, TN={pooled_b['tn']}); "
        f"paired mean delta B - A = {delta_txt} (TP {tp_delta:+d}, FN {fn_delta:+d}, FP {fp_delta:+d}). "
        f"{consistency_en} Because thalach requires an exercise stress test and this evaluation is restricted to "
        f"train/CV development data (T10 holdout untouched), Variant B must not be deployed into the inference "
        f"flow without an independent evaluation protocol."
    )

    return {
        "direction": direction,
        "deployment_recommendation": "do_not_deploy_without_independent_evaluation",
        "availability_constraint": availability_constraint,
        "scope_limitation": scope_limitation,
        "summary_vi": summary_vi,
        "summary_en": summary_en,
    }


def _assert_close_optional(observed, expected, *, tolerance, prefix, suffix=""):
    if (observed is None) != (expected is None):
        raise ValueError(f"{prefix} None mismatch{suffix}: {observed} vs {expected}")
    if expected is None:
        return 0.0
    diff = abs(float(observed) - float(expected))
    if not isfinite(diff) or diff > tolerance:
        raise ValueError(f"{prefix} mismatch{suffix}: {observed} vs {expected} (diff={diff})")
    return diff


def verify_predictions_against_metrics(
    predictions_path,
    metrics_path,
    split_entry,
    *,
    folds_path=None,
    tolerance=RECOMPUTE_TOLERANCE,
):
    """Independently recompute fold and CV metrics from predictions.csv and assert match with metrics.csv."""
    pred_path = Path(predictions_path)
    met_path = Path(metrics_path)

    train_ids = set(split_entry["train_ids"])
    test_ids = set(split_entry["test_ids"])
    expected_fold_by_id = {
        sid: f"cv_fold_{fold['fold']}"
        for fold in split_entry["folds"]
        for sid in fold["validation_ids"]
    }

    by_variant_fold = {variant: {f"cv_fold_{i}": [] for i in range(1, 6)} for variant in VARIANTS}
    by_variant_id = {variant: {} for variant in VARIANTS}
    total_rows = 0

    with pred_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != PREDICTION_FIELDS:
            raise ValueError(f"predictions.csv header mismatch: {reader.fieldnames}")
        for row_num, row in enumerate(reader, 2):
            _check_csv_row(row, f"predictions.csv line {row_num}")
            total_rows += 1
            if row["dataset"] != DATASET or row["experiment"] != EXPERIMENT_NAME:
                raise ValueError(f"unexpected dataset/experiment in predictions.csv: {row}")
            variant = row["variant"]
            if variant not in by_variant_fold:
                raise ValueError(f"unexpected variant in predictions.csv: {variant}")
            split = row["split"]
            if split not in by_variant_fold[variant]:
                raise ValueError(f"unexpected split in predictions.csv (expected cv_fold_1..5): {split}")
            sid = row["sample_id"]
            if sid in test_ids:
                raise ValueError(f"holdout test ID leaked into predictions.csv: {sid}")
            if sid not in train_ids:
                raise ValueError(f"unknown sample_id in predictions.csv: {sid}")
            if sid in by_variant_id[variant]:
                raise ValueError(f"duplicate sample_id for {variant} in predictions.csv: {sid}")
            if expected_fold_by_id[sid] != split:
                raise ValueError(
                    f"sample {sid} recorded in {split}, expected {expected_fold_by_id[sid]}"
                )
            y_true = int(row["y_true"])
            y_pred = int(row["y_pred"])
            score = _parse_finite_float(row["score"], f"predictions.csv line {row_num} score")
            covered = int(row["covered"])
            if covered != 1 or y_true not in (0, 1) or y_pred not in (0, 1) or not (0.0 <= score <= 1.0):
                raise ValueError(f"invalid prediction values in predictions.csv: {row}")
            if y_pred != int(score >= THRESHOLD):
                raise ValueError(f"y_pred does not match threshold {THRESHOLD} for {sid} ({variant})")
            by_variant_id[variant][sid] = (split, y_true, y_pred, score)
            by_variant_fold[variant][split].append((y_true, y_pred, score))

    expected_total = 2 * len(train_ids)
    if total_rows != expected_total:
        raise ValueError(f"predictions.csv row count {total_rows} != expected {expected_total}")
    for variant in VARIANTS:
        if set(by_variant_id[variant]) != train_ids:
            raise ValueError(f"predictions.csv {variant} IDs do not match train_ids exactly")
    for sid in train_ids:
        split_a, y_a, _, _ = by_variant_id[VARIANT_A][sid]
        split_b, y_b, _, _ = by_variant_id[VARIANT_B][sid]
        if split_a != split_b or y_a != y_b:
            raise ValueError(f"A/B pairing mismatch for {sid}: A=({split_a},{y_a}) vs B=({split_b},{y_b})")

    # Recompute all per-fold and aggregate metrics from predictions.csv.
    recomputed = {}
    recomputed_folds = {variant: {} for variant in VARIANTS}
    for variant in VARIANTS:
        fold_dicts = []
        for fold_num in range(1, 6):
            split = f"cv_fold_{fold_num}"
            entries = by_variant_fold[variant][split]
            y_true = [item[0] for item in entries]
            y_pred = [item[1] for item in entries]
            scores = [item[2] for item in entries]
            values, _ = binary_metrics(y_true, y_pred, scores)
            fold_dicts.append(values)
            recomputed_folds[variant][split] = (len(entries), values)
            for metric_name, val in values.items():
                recomputed[(variant, split, metric_name)] = (len(entries), val, None)
            recomputed[(variant, split, "coverage")] = (len(entries), 1.0, None)

        agg = aggregate_metrics(fold_dicts)
        for metric_name in SCALAR_METRICS:
            mean_val, std_val = agg[metric_name]
            recomputed[(variant, "cv", metric_name)] = (len(train_ids), mean_val, std_val)
        for metric_name in COUNT_METRICS:
            recomputed[(variant, "cv", metric_name)] = (
                len(train_ids),
                sum(fold[metric_name] for fold in fold_dicts),
                None,
            )
        recomputed[(variant, "cv", "coverage")] = (len(train_ids), 1.0, 0.0)

    # Read metrics.csv and compare every cell.
    observed = {}
    with met_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != METRIC_FIELDS:
            raise ValueError(f"metrics.csv header mismatch: {reader.fieldnames}")
        for row_num, row in enumerate(reader, 2):
            _check_csv_row(row, f"metrics.csv line {row_num}")
            if row["dataset"] != DATASET or row["experiment"] != EXPERIMENT_NAME or row["subset"] != "all":
                raise ValueError(f"unexpected metadata columns in metrics.csv: {row}")
            key = (row["variant"], row["split"], row["metric"])
            if key in observed:
                raise ValueError(f"duplicate metric key in metrics.csv: {key}")
            n_val = int(row["n"])
            if n_val <= 0:
                raise ValueError(f"metrics.csv non-positive n for {key}: {n_val}")
            raw_value = row["value"].strip()
            raw_std = row["std"].strip()
            if raw_value == "":
                val = None
            elif row["metric"] in COUNT_METRICS:
                val = int(raw_value)
            else:
                val = _parse_finite_float(raw_value, f"metrics.csv line {row_num} value")
            std = None if raw_std == "" else _parse_finite_float(raw_std, f"metrics.csv line {row_num} std")
            observed[key] = (n_val, val, std)

    if set(observed) != set(recomputed):
        missing = sorted(set(recomputed) - set(observed))
        extra = sorted(set(observed) - set(recomputed))
        raise ValueError(f"metrics.csv keys differ from recomputed metrics (missing={missing}, extra={extra})")

    max_abs_diff = 0.0
    for key, (exp_n, exp_val, exp_std) in recomputed.items():
        obs_n, obs_val, obs_std = observed[key]
        if obs_n != exp_n:
            raise ValueError(f"metrics.csv n mismatch for {key}: {obs_n} != {exp_n}")
        max_abs_diff = max(
            max_abs_diff,
            _assert_close_optional(obs_val, exp_val, tolerance=tolerance, prefix="metrics.csv value", suffix=f" for {key}"),
            _assert_close_optional(obs_std, exp_std, tolerance=tolerance, prefix="metrics.csv std", suffix=f" for {key}"),
        )

    folds_csv_verified = False
    if folds_path is not None:
        fpath = Path(folds_path)
        with fpath.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != FOLD_TABLE_FIELDS:
                raise ValueError(f"folds CSV header mismatch in {fpath}: {reader.fieldnames}")
            fold_rows = list(reader)
        if len(fold_rows) != 5:
            raise ValueError(f"folds CSV expected 5 rows, got {len(fold_rows)}")
        for expected_fold_num, row in enumerate(fold_rows, 1):
            _check_csv_row(row, f"folds CSV row {expected_fold_num}")
            split = f"cv_fold_{expected_fold_num}"
            if int(row["fold"]) != expected_fold_num or row["split"] != split:
                raise ValueError(f"folds CSV fold/split mismatch on row {expected_fold_num}: {row}")
            n_a, m_a = recomputed_folds[VARIANT_A][split]
            n_b, m_b = recomputed_folds[VARIANT_B][split]
            if int(row["n_val"]) != n_a or n_a != n_b:
                raise ValueError(f"folds CSV n_val mismatch for {split}: {row['n_val']} vs {n_a}")

            expected_floats = {
                "f1_a": m_a["f1"],
                "f1_b": m_b["f1"],
                "delta_f1": None if (m_a["f1"] is None or m_b["f1"] is None) else m_b["f1"] - m_a["f1"],
                "recall_a": m_a["recall"],
                "recall_b": m_b["recall"],
                "delta_recall": (
                    None if (m_a["recall"] is None or m_b["recall"] is None) else m_b["recall"] - m_a["recall"]
                ),
            }
            for col, exp_val in expected_floats.items():
                raw = row[col].strip()
                obs_val = None if raw == "" else _parse_finite_float(raw, f"folds CSV {split}.{col}")
                max_abs_diff = max(
                    max_abs_diff,
                    _assert_close_optional(obs_val, exp_val, tolerance=tolerance, prefix=f"folds CSV {split}.{col}"),
                )
            for col, exp_int in (
                ("fp_a", m_a["fp"]),
                ("fp_b", m_b["fp"]),
                ("fn_a", m_a["fn"]),
                ("fn_b", m_b["fn"]),
                ("tp_a", m_a["tp"]),
                ("tp_b", m_b["tp"]),
                ("tn_a", m_a["tn"]),
                ("tn_b", m_b["tn"]),
            ):
                obs_int = int(row[col])
                if obs_int != exp_int:
                    raise ValueError(f"folds CSV {split}.{col} mismatch: {obs_int} != {exp_int}")
        folds_csv_verified = True

    result = {
        "passed": True,
        "tolerance": tolerance,
        "total_rows": total_rows,
        "rows_per_variant": {variant: len(by_variant_id[variant]) for variant in VARIANTS},
        "exact_train_id_match": True,
        "holdout_ids_present": 0,
        "paired_fold_and_label_match": True,
        "per_fold_metrics_match": True,
        "aggregate_cv_metrics_match": True,
        "max_abs_diff": max_abs_diff,
    }
    if folds_csv_verified:
        result["folds_csv_match"] = True
    return result


def _validate_target_dir_path(path, label):
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"{label} path exists and is not a directory: {path}")


def run_cleveland_ab(
    cleveland_path,
    *,
    output_dir,
    artifacts_dir=DEFAULT_ARTIFACTS_DIR,
    metadata_manifest_path=DEFAULT_METADATA_MANIFEST,
    split_manifest_path=DEFAULT_SPLIT_MANIFEST,
    t10_lock_path=DEFAULT_T10_LOCK,
    t06_metrics_path=DEFAULT_T06_METRICS,
    seed=DEFAULT_SEED,
    force=False,
    require_verified_release=True,
    verify_t06=True,
    trained_at=None,
):
    """Execute the locked Cleveland A/B 5-fold CV experiment and emit run + artifact files."""
    output = Path(output_dir)
    _validate_target_dir_path(output, "output")
    if output.exists() and not force:
        raise FileExistsError(f"output already exists: {output} (pass --force to overwrite)")
    if artifacts_dir is not None:
        _validate_target_dir_path(Path(artifacts_dir), "artifacts")
    if trained_at is not None and (not isinstance(trained_at, str) or not trained_at.strip()):
        raise ValueError("trained_at must be a non-empty ISO-8601 string")
    if verify_t06 and t06_metrics_path is None:
        raise ValueError("t06_metrics_path is required when verify_t06=True")

    source_path = Path(cleveland_path)
    t03_manifest = _read_json_object(metadata_manifest_path, "T03 metadata manifest")
    t04_manifest = _read_json_object(split_manifest_path, "T04 split manifest")
    t10_lock = _read_json_object(t10_lock_path, "T10 lock manifest")

    samples_a, meta_a = load_cleveland(source_path)
    samples_b, meta_b = load_cleveland_v2(source_path)

    sha_verification = verify_source_and_manifests(
        meta_a,
        meta_b,
        t03_manifest,
        t04_manifest,
        t10_lock,
        split_manifest_path=split_manifest_path,
        seed=seed,
        require_verified_release=require_verified_release,
    )

    split_entry = t04_manifest[DATASET]
    train_a, train_b = validate_cleveland_split(
        samples_a, samples_b, meta_a, meta_b, split_entry, seed=seed
    )

    manifest_a = dict(split_entry, feature_order=list(FEATURES_A))
    manifest_b = dict(split_entry, feature_order=list(FEATURES_B))

    fold_metrics = {VARIANT_A: [], VARIANT_B: []}
    preprocessor_stats = {VARIANT_A: {}, VARIANT_B: {}}
    metric_output = []
    prediction_output = []
    undefined_metrics = {}
    paired_folds = []

    for fold in split_entry["folds"]:
        fold_num = fold["fold"]
        fold_split = f"cv_fold_{fold_num}"

        parts_a = prepare_fold(train_a, manifest_a, fold_num)
        parts_b = prepare_fold(train_b, manifest_b, fold_num)

        # Invariant guard: Variant B must match Variant A bitwise on IDs, labels, and the first 3 columns.
        if parts_a.train.sample_ids != parts_b.train.sample_ids:
            raise ValueError(f"{fold_split}: train sample IDs diverged between A and B")
        if parts_a.validation.sample_ids != parts_b.validation.sample_ids:
            raise ValueError(f"{fold_split}: validation sample IDs diverged between A and B")
        if not np.array_equal(parts_a.train.y, parts_b.train.y) or not np.array_equal(
            parts_a.validation.y, parts_b.validation.y
        ):
            raise ValueError(f"{fold_split}: labels diverged between A and B")
        if set(parts_a.train.y.tolist()) != {0, 1}:
            raise ValueError(
                f"{fold_split}: training split must contain both binary classes {{0, 1}} for GaussianNBScratch"
            )
        if not np.array_equal(parts_a.train.X, parts_b.train.X[:, :3]) or not np.array_equal(
            parts_a.validation.X, parts_b.validation.X[:, :3]
        ):
            raise ValueError(f"{fold_split}: first 3 preprocessed columns diverged between A and B")
        if (
            not np.array_equal(parts_a.preprocessor.medians, parts_b.preprocessor.medians[:3])
            or not np.array_equal(parts_a.preprocessor.means, parts_b.preprocessor.means[:3])
            or not np.array_equal(parts_a.preprocessor.scales, parts_b.preprocessor.scales[:3])
        ):
            raise ValueError(f"{fold_split}: preprocessor statistics on age/bp/chol diverged between A and B")

        fold_results = {}
        for variant, parts in ((VARIANT_A, parts_a), (VARIANT_B, parts_b)):
            prep = parts.preprocessor
            preprocessor_stats[variant][fold_split] = {
                "n_fit_train": int(len(parts.train.sample_ids)),
                "n_validation": int(len(parts.validation.sample_ids)),
                "feature_order": list(prep.feature_order),
                "medians": [float(v) for v in prep.medians.tolist()],
                "means": [float(v) for v in prep.means.tolist()],
                "scales": [float(v) for v in prep.scales.tolist()],
            }

            model = new_model(MODEL_VARIANT).fit(parts.train.X, parts.train.y)
            scores = model.predict_proba(parts.validation.X)
            labels = (scores >= THRESHOLD).astype(int)
            metrics, reasons = binary_metrics(parts.validation.y, labels, scores)
            fold_metrics[variant].append(metrics)
            fold_results[variant] = metrics
            if reasons:
                undefined_metrics.setdefault(variant, {})[fold_split] = reasons

            metric_output.extend(
                _metric_rows(
                    variant,
                    fold_split,
                    len(scores),
                    {name: (value, None) for name, value in metrics.items()} | {"coverage": (1.0, None)},
                )
            )
            prediction_output.extend(
                (
                    DATASET,
                    sid,
                    fold_split,
                    EXPERIMENT_NAME,
                    variant,
                    int(truth),
                    int(label),
                    float(score),
                    1,
                )
                for sid, truth, label, score in zip(
                    parts.validation.sample_ids,
                    parts.validation.y,
                    labels,
                    scores,
                    strict=True,
                )
            )

        res_a = fold_results[VARIANT_A]
        res_b = fold_results[VARIANT_B]
        delta_f1 = None if (res_a["f1"] is None or res_b["f1"] is None) else res_b["f1"] - res_a["f1"]
        delta_recall = (
            None if (res_a["recall"] is None or res_b["recall"] is None) else res_b["recall"] - res_a["recall"]
        )
        if delta_f1 is None:
            winner = "undefined"
        elif delta_f1 > 0:
            winner = "B"
        elif delta_f1 < 0:
            winner = "A"
        else:
            winner = "tie"
        paired_folds.append(
            {
                "fold": fold_num,
                "split": fold_split,
                "n_val": int(len(parts_a.validation.sample_ids)),
                "f1_a": res_a["f1"],
                "f1_b": res_b["f1"],
                "delta_f1": delta_f1,
                "recall_a": res_a["recall"],
                "recall_b": res_b["recall"],
                "delta_recall": delta_recall,
                "precision_a": res_a["precision"],
                "precision_b": res_b["precision"],
                "accuracy_a": res_a["accuracy"],
                "accuracy_b": res_b["accuracy"],
                "roc_auc_a": res_a["roc_auc"],
                "roc_auc_b": res_b["roc_auc"],
                "fp_a": res_a["fp"],
                "fp_b": res_b["fp"],
                "fn_a": res_a["fn"],
                "fn_b": res_b["fn"],
                "tp_a": res_a["tp"],
                "tp_b": res_b["tp"],
                "tn_a": res_a["tn"],
                "tn_b": res_b["tn"],
                "winner": winner,
            }
        )

    summary_by_variant = {variant: aggregate_metrics(fold_metrics[variant]) for variant in VARIANTS}

    t06_verification = None
    if verify_t06:
        t06_verification = verify_t06_baseline(
            fold_metrics[VARIANT_A],
            summary_by_variant[VARIANT_A],
            t06_metrics_path,
            tolerance=T06_TOLERANCE,
        )

    n_train = len(train_a)
    for variant in VARIANTS:
        agg = summary_by_variant[variant]
        means = {name: agg[name] for name in SCALAR_METRICS}
        pooled_counts = {
            name: (sum(fold[name] for fold in fold_metrics[variant]), None) for name in COUNT_METRICS
        }
        metric_output.extend(
            _metric_rows(
                variant,
                "cv",
                n_train,
                means | pooled_counts | {"coverage": (1.0, 0.0)},
            )
        )

    variant_a_stats = _variant_summary(summary_by_variant[VARIANT_A], fold_metrics[VARIANT_A])
    variant_b_stats = _variant_summary(summary_by_variant[VARIANT_B], fold_metrics[VARIANT_B])

    f1_deltas = [row["delta_f1"] for row in paired_folds if row["delta_f1"] is not None]
    recall_deltas = [row["delta_recall"] for row in paired_folds if row["delta_recall"] is not None]
    mean_delta_f1, std_delta_f1 = _population_mean_std(f1_deltas)
    mean_delta_recall, std_delta_recall = _population_mean_std(recall_deltas)
    mean_delta_roc_auc = (
        None
        if (variant_a_stats["roc_auc_mean"] is None or variant_b_stats["roc_auc_mean"] is None)
        else variant_b_stats["roc_auc_mean"] - variant_a_stats["roc_auc_mean"]
    )
    pooled_a = variant_a_stats["pooled"]
    pooled_b = variant_b_stats["pooled"]
    comparison = {
        "mean_delta_f1": mean_delta_f1,
        "std_delta_f1": std_delta_f1,
        "min_delta_f1": min(f1_deltas) if f1_deltas else None,
        "max_delta_f1": max(f1_deltas) if f1_deltas else None,
        "mean_delta_recall": mean_delta_recall,
        "std_delta_recall": std_delta_recall,
        "mean_delta_roc_auc": mean_delta_roc_auc,
        "fold_outcomes": {
            "b_wins": sum(1 for row in paired_folds if row["winner"] == "B"),
            "b_losses": sum(1 for row in paired_folds if row["winner"] == "A"),
            "ties": sum(1 for row in paired_folds if row["winner"] == "tie"),
        },
        "pooled_delta": {
            "tp": pooled_b["tp"] - pooled_a["tp"],
            "fp": pooled_b["fp"] - pooled_a["fp"],
            "fn": pooled_b["fn"] - pooled_a["fn"],
            "tn": pooled_b["tn"] - pooled_a["tn"],
            "recall": (
                None
                if (pooled_a["recall"] is None or pooled_b["recall"] is None)
                else pooled_b["recall"] - pooled_a["recall"]
            ),
            "f1": (
                None
                if (pooled_a["f1"] is None or pooled_b["f1"] is None)
                else pooled_b["f1"] - pooled_a["f1"]
            ),
        },
    }

    conclusion = _build_conclusion(
        variant_a_stats, variant_b_stats, comparison, n_train, total_folds=len(paired_folds)
    )

    source_file = (
        CANONICAL_SOURCE_FILE
        if sha_verification["matches_verified_release"]
        else source_path.name
    )
    source_block = {
        "file": source_file,
        "release": meta_a["source"]["release"],
        "record_url": meta_a["source"]["record_url"],
        "download_url": meta_a["source"]["download_url"],
        "archive_member": meta_a["source"]["archive_member"],
        "license": meta_a["source"]["license"],
        "terms_status": meta_a["source"]["terms_status"],
        **sha_verification,
    }
    manifests_block = {
        "metadata_manifest": _manifest_ref(metadata_manifest_path),
        "metadata_manifest_sha256": _sha256_file(metadata_manifest_path),
        "split_manifest": _manifest_ref(split_manifest_path),
        "split_manifest_sha256": sha_verification["split_manifest_sha256"],
        "t10_lock": _manifest_ref(t10_lock_path),
        "t10_lock_sha256": _sha256_file(t10_lock_path),
    }
    if verify_t06 and t06_metrics_path is not None:
        manifests_block["t06_metrics"] = _manifest_ref(t06_metrics_path)
        manifests_block["t06_metrics_sha256"] = _sha256_file(t06_metrics_path)

    reproduction_command = (
        f".venv/bin/python -B -m scripts.v2_cleveland_ab "
        f"--cleveland /path/to/{CANONICAL_SOURCE_FILE} --seed {seed} --run-id {output.name}"
    )

    variants_schema = {
        VARIANT_A: {
            "label": "Variant A (V1 3 features)",
            "schema_version": "v1",
            "feature_order": list(meta_a["feature_order"]),
            "feature_sources": dict(meta_a["feature_sources"]),
            "feature_units": dict(meta_a["feature_units"]),
        },
        VARIANT_B: {
            "label": "Variant B (V2 4 features + thalach)",
            "schema_version": "v2",
            "feature_order": list(meta_b["feature_order"]),
            "feature_sources": dict(meta_b["feature_sources"]),
            "feature_units": dict(meta_b["feature_units"]),
            "added_feature": {
                "feature": "thalach",
                "source_column": "thalach",
                "unit": meta_b["feature_units"]["thalach"],
                "availability_note": "Requires exercise stress test (maximum heart rate achieved)",
            },
        },
    }

    run_metadata = {
        "run_id": output.name,
        "task": "V2-04",
        "trained_at": trained_at if trained_at is not None else datetime.now(timezone.utc).isoformat(),
        "stage": "cv_ab",
        "dataset": DATASET,
        "seed": seed,
        "n_folds": 5,
        "n_train": n_train,
        "n_holdout": len(split_entry["test_ids"]),
        "holdout_untouched": True,
        "fold_sizes": [len(fold["validation_ids"]) for fold in split_entry["folds"]],
        "prediction_rows": len(prediction_output),
        "threshold": THRESHOLD,
        "model": MODEL_VARIANT,
        "model_name": NAMES[MODEL_VARIANT],
        "model_config": CONFIG[MODEL_VARIANT],
        "preprocessing": "median then population standardization, fitted only on fold train",
        "cv_aggregation": (
            "macro mean and population std (ddof=0) across 5 folds; "
            "confusion counts summed across disjoint out-of-fold validation predictions"
        ),
        "variants": {
            VARIANT_A: {
                **variants_schema[VARIANT_A],
                "preprocessor_stats_by_fold": preprocessor_stats[VARIANT_A],
            },
            VARIANT_B: {
                **variants_schema[VARIANT_B],
                "preprocessor_stats_by_fold": preprocessor_stats[VARIANT_B],
            },
        },
        "source": source_block,
        "manifests": manifests_block,
        "split_manifest": "split_manifest.json",
        "t06_baseline_verification": t06_verification,
        "undefined_metrics": undefined_metrics,
        "reproduction_command": reproduction_command,
    }

    fold_csv_rows = [
        tuple(row[field] for field in FOLD_TABLE_FIELDS)
        for row in paired_folds
    ]

    output.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=".run-", dir=output.parent))
    stage_dir = None
    recompute_verification = None
    try:
        temp_metrics = temp_dir / "metrics.csv"
        temp_predictions = temp_dir / "predictions.csv"
        _write_csv(temp_metrics, METRIC_FIELDS, metric_output)
        _write_csv(temp_predictions, PREDICTION_FIELDS, prediction_output)
        _write_json(temp_dir / "split_manifest.json", {DATASET: split_entry})

        folds_check_path = None
        if artifacts_dir is not None:
            art_dir = Path(artifacts_dir)
            art_dir.mkdir(parents=True, exist_ok=True)
            stage_dir = Path(tempfile.mkdtemp(prefix=".art-", dir=art_dir))
            folds_check_path = stage_dir / "v2_cleveland_ab_folds.csv"
            _write_csv(folds_check_path, FOLD_TABLE_FIELDS, fold_csv_rows)

        recompute_verification = verify_predictions_against_metrics(
            temp_predictions,
            temp_metrics,
            split_entry,
            folds_path=folds_check_path,
            tolerance=RECOMPUTE_TOLERANCE,
        )
        run_metadata["predictions_recomputation_verification"] = recompute_verification
        _write_json(temp_dir / "metadata.json", run_metadata)

        metrics_bytes = temp_metrics.read_bytes()
        temp_dir.chmod(0o755)

        summary_payload = {
            "task": "V2-04",
            "run_id": output.name,
            "dataset": DATASET,
            "split": "train_cv_5fold",
            "holdout_untouched": True,
            "seed": seed,
            "n_folds": 5,
            "n_train": n_train,
            "n_oof_predictions_per_variant": n_train,
            "n_oof_predictions_total": len(prediction_output),
            "model": MODEL_VARIANT,
            "model_name": NAMES[MODEL_VARIANT],
            "model_config": CONFIG[MODEL_VARIANT],
            "threshold": THRESHOLD,
            "preprocessing": "median then population standardization, fitted only on fold train",
            "source": source_block,
            "manifests": manifests_block,
            "variants": variants_schema,
            "t06_baseline_verification": t06_verification,
            "folds": paired_folds,
            "summary": {
                VARIANT_A: variant_a_stats,
                VARIANT_B: variant_b_stats,
                "comparison_b_minus_a": comparison,
            },
            "predictions_recomputation_verification": recompute_verification,
            "conclusion": conclusion,
            "reproduction_command": reproduction_command,
            "outputs": {
                "folds_csv": "v2_cleveland_ab_folds.csv",
                "metrics_csv": "v2_cleveland_ab_metrics.csv",
                "summary_json": "v2_cleveland_ab_summary.json",
            },
        }

        if stage_dir is not None:
            (stage_dir / "v2_cleveland_ab_metrics.csv").write_bytes(metrics_bytes)
            _write_json(stage_dir / "v2_cleveland_ab_summary.json", summary_payload)

        _validate_target_dir_path(output, "output")
        backup = None
        if output.exists():
            if not force:
                raise FileExistsError(f"output already exists: {output} (pass --force to overwrite)")
            backup = Path(tempfile.mkdtemp(prefix=".backup-", dir=output.parent))
            backup.rmdir()
            output.rename(backup)
        try:
            temp_dir.rename(output)
        except Exception:
            if backup is not None and backup.exists() and not output.exists():
                backup.rename(output)
            raise
        else:
            if backup is not None and backup.exists():
                shutil.rmtree(backup)

        if stage_dir is not None:
            art_dir = Path(artifacts_dir)
            for name in (
                "v2_cleveland_ab_folds.csv",
                "v2_cleveland_ab_metrics.csv",
                "v2_cleveland_ab_summary.json",
            ):
                (stage_dir / name).replace(art_dir / name)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir)

    return summary_payload


def _fmt_metric(value, fmt=".4f"):
    return "N/A" if value is None else format(value, fmt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cleveland",
        type=Path,
        help=f"Path to UCI Heart Disease #45 {CANONICAL_SOURCE_FILE}",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help=f"Directory containing {CANONICAL_SOURCE_FILE} (used if --cleveland is omitted)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Locked manifest seed (default: 42)")
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID, help=f"Run directory name (default: {DEFAULT_RUN_ID})")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Parent directory for run outputs (default: results/)",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Output directory for committed deterministic V2-04 artifacts (default: docs/v2/artifacts/)",
    )
    parser.add_argument(
        "--no-artifacts",
        action="store_true",
        help="Skip exporting summary/folds/metrics artifacts to --artifacts-dir",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow atomically overwriting an existing run directory",
    )
    parser.add_argument(
        "--metadata-manifest",
        type=Path,
        default=DEFAULT_METADATA_MANIFEST,
        help="Path to T03 dataset metadata manifest JSON",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=DEFAULT_SPLIT_MANIFEST,
        help="Path to T04 split manifest JSON",
    )
    parser.add_argument(
        "--t10-lock",
        type=Path,
        default=DEFAULT_T10_LOCK,
        help="Path to T10 lock JSON",
    )
    parser.add_argument(
        "--t06-metrics",
        type=Path,
        default=DEFAULT_T06_METRICS,
        help="Path to T06 CV metrics.csv for Variant A baseline verification",
    )
    parser.add_argument(
        "--trained-at",
        default=None,
        help="Optional fixed UTC ISO-8601 timestamp for metadata.json replay",
    )
    args = parser.parse_args(argv)

    if args.run_id in {"", ".", ".."} or Path(args.run_id).name != args.run_id:
        parser.error("run ID must be a single directory name")

    cleveland_path = args.cleveland
    if cleveland_path is None:
        if args.data_dir is not None:
            cleveland_path = args.data_dir / CANONICAL_SOURCE_FILE
        else:
            parser.error(f"provide --cleveland /path/to/{CANONICAL_SOURCE_FILE} (or --data-dir)")

    output_dir = args.results_dir / args.run_id
    artifacts_dir = None if args.no_artifacts else args.artifacts_dir

    try:
        summary = run_cleveland_ab(
            cleveland_path,
            output_dir=output_dir,
            artifacts_dir=artifacts_dir,
            metadata_manifest_path=args.metadata_manifest,
            split_manifest_path=args.split_manifest,
            t10_lock_path=args.t10_lock,
            t06_metrics_path=args.t06_metrics,
            seed=args.seed,
            force=args.force,
            require_verified_release=True,
            verify_t06=True,
            trained_at=args.trained_at,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    a_stats = summary["summary"][VARIANT_A]
    b_stats = summary["summary"][VARIANT_B]
    comp = summary["summary"]["comparison_b_minus_a"]
    outcomes = comp["fold_outcomes"]
    print(f"[V2-04] SHA-256 verified ({summary['source']['sha256']}) across loader/T03/T04/T10")
    print(
        f"[V2-04] T06 Variant A gate PASSED "
        f"(mean F1={_fmt_metric(a_stats['f1_mean'], '.10f')}, std={_fmt_metric(a_stats['f1_std'], '.10f')}, "
        f"max_abs_diff={summary['t06_baseline_verification']['max_abs_diff']:.3e})"
    )
    for row in summary["folds"]:
        print(
            f"  {row['split']} (n={row['n_val']}): "
            f"A F1={_fmt_metric(row['f1_a'])} (rec={_fmt_metric(row['recall_a'])}, FP={row['fp_a']}, FN={row['fn_a']}) | "
            f"B F1={_fmt_metric(row['f1_b'])} (rec={_fmt_metric(row['recall_b'])}, FP={row['fp_b']}, FN={row['fn_b']}) | "
            f"dF1={_fmt_metric(row['delta_f1'], '+.4f')} [{row['winner']}]"
        )
    print(
        f"[V2-04] Aggregate CV (n={summary['n_train']}, OOF rows={summary['n_oof_predictions_total']}): "
        f"A F1={_fmt_metric(a_stats['f1_mean'])}±{_fmt_metric(a_stats['f1_std'])} | "
        f"B F1={_fmt_metric(b_stats['f1_mean'])}±{_fmt_metric(b_stats['f1_std'])} | "
        f"delta(B-A)={_fmt_metric(comp['mean_delta_f1'], '+.4f')} | "
        f"W/L/T={outcomes['b_wins']}/{outcomes['b_losses']}/{outcomes['ties']}"
    )
    print(
        f"[V2-04] Pooled OOF: "
        f"A(TP={a_stats['pooled']['tp']}, FP={a_stats['pooled']['fp']}, FN={a_stats['pooled']['fn']}, TN={a_stats['pooled']['tn']}) | "
        f"B(TP={b_stats['pooled']['tp']}, FP={b_stats['pooled']['fp']}, FN={b_stats['pooled']['fn']}, TN={b_stats['pooled']['tn']})"
    )
    print(f"[V2-04] Wrote run to {output_dir}" + (f" and artifacts to {artifacts_dir}" if artifacts_dir else ""))


if __name__ == "__main__":
    main()
