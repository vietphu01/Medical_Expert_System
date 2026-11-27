"""Build reproducible V2-05 charts and manifest using pandas and Matplotlib."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from medical_expert.ml.runtime import CONFIG as MODEL_CONFIG
from medical_expert.ml.runtime import NAMES as MODEL_NAMES


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_T06_METRICS = ROOT / "results/t06-cv-seed42/metrics.csv"
DEFAULT_T10_METRICS = ROOT / "results/t10-test-seed42/metrics.csv"
DEFAULT_CLEVELAND_FOLDS = ROOT / "docs/v2/artifacts/v2_cleveland_ab_folds.csv"
DEFAULT_CLEVELAND_SUMMARY = ROOT / "docs/v2/artifacts/v2_cleveland_ab_summary.json"
DEFAULT_TRAIN_LABELS = ROOT / "docs/v2/artifacts/v2_train_labels.csv"
DEFAULT_TRAIN_MISSING = ROOT / "docs/v2/artifacts/v2_train_missing.csv"
DEFAULT_CHARTS_DIR = ROOT / "medical_expert/web/static/charts"
DEFAULT_ARTIFACTS_DIR = ROOT / "docs/v2/artifacts"

PIMA_CV_FILENAME = "v2_pima_v1_cv_models.csv"
PIMA_HOLDOUT_FILENAME = "v2_pima_v1_holdout_counts.csv"
MANIFEST_FILENAME = "v2_charts_manifest.json"

FIG1_PNG = "v2_pima_v1_model_selection.png"
FIG2_PNG = "v2_pima_v1_rule_impact.png"
FIG3_PNG = "v2_cleveland_v2_ab_folds.png"

REPRODUCTION_COMMAND = ".venv/bin/python -B -m scripts.v2_build_charts"
PNG_METADATA = {"Software": "Medical Expert System V2-05 (Matplotlib)"}

VARIANT_ORDER = list(MODEL_CONFIG.keys())
VARIANT_DISPLAY_SHORT = {
    "knn": "K-Nearest Neighbors (k=7)",
    "tree": "Decision Tree (ID3)",
    "ensemble": "Ensemble Voting",
    "gaussian_nb": "Gaussian Naive Bayes",
    "logistic": "Logistic Regression",
    "majority": "Baseline lớp phổ biến",
}

PIMA_CV_COLUMNS = [
    "dataset",
    "version",
    "split",
    "seed",
    "n_train",
    "variant",
    "model_name",
    "is_selected",
    "is_baseline",
    "f1_mean",
    "f1_std",
    "f1_fold_1",
    "f1_fold_2",
    "f1_fold_3",
    "f1_fold_4",
    "f1_fold_5",
    "accuracy_mean",
    "precision_mean",
    "recall_mean",
    "roc_auc_mean",
    "tp_oof",
    "fp_oof",
    "fn_oof",
    "tn_oof",
]

PIMA_HOLDOUT_COLUMNS = [
    "dataset",
    "version",
    "split",
    "subset",
    "n_holdout",
    "variant",
    "variant_label",
    "tp",
    "fn",
    "fp",
    "tn",
    "f1",
    "recall",
    "precision",
    "accuracy",
    "roc_auc",
    "coverage",
]

REQUIRED_CLEVELAND_FOLD_COLUMNS = [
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
]

# Harmonized clinical palette matching workspace.css tokens
PALETTE = {
    "ink": "#102a29",
    "muted": "#4b6563",
    "grid": "#dce6e3",
    "spine": "#9bb4ad",
    "surface": "#ffffff",
    "surface_tint": "#f5faf8",
    "brand": "#0f6f62",
    "brand_light": "#5fb8a9",
    "slate": "#5b7980",
    "slate_light": "#93aeb3",
    "baseline": "#94a3a1",
    "crimson": "#be123c",
    "crimson_soft": "#fdecef",
    "amber": "#b45309",
    "amber_soft": "#fef3e2",
    "teal_soft": "#e6f6f3",
    "indigo": "#3730a3",
    "indigo_soft": "#eef2ff",
}


def _repo_rel(path):
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.name


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _png_dimensions(path):
    raw = Path(path).read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Tệp không phải PNG hợp lệ: {path}")
    width, height = struct.unpack(">II", raw[16:24])
    return int(width), int(height)


def _configure_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": PALETTE["spine"],
            "axes.linewidth": 0.9,
            "axes.facecolor": PALETTE["surface"],
            "figure.facecolor": PALETTE["surface"],
            "savefig.facecolor": PALETTE["surface"],
            "text.color": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "axes.unicode_minus": True,
        }
    )


def _float_or_none(value):
    if value is None or pd.isna(value):
        return None
    return float(value)


def _int_value(value):
    return int(round(float(value)))


def _parse_bool_series(series, column_name):
    """Parse boolean CSV columns strictly without turning string 'false' into True."""
    parsed = []
    for raw in series:
        if isinstance(raw, (bool, np.bool_)):
            parsed.append(bool(raw))
        elif isinstance(raw, (int, np.integer)) and int(raw) in (0, 1):
            parsed.append(bool(int(raw)))
        elif isinstance(raw, str):
            norm = raw.strip().lower()
            if norm in {"true", "1", "yes"}:
                parsed.append(True)
            elif norm in {"false", "0", "no"}:
                parsed.append(False)
            else:
                raise ValueError(f"Giá trị boolean không hợp lệ ở cột '{column_name}': {raw!r}")
        else:
            raise ValueError(f"Giá trị boolean không hợp lệ ở cột '{column_name}': {raw!r}")
    return pd.Series(parsed, index=series.index, dtype=bool)


def _require_numeric_finite(df, columns, context):
    for col in columns:
        nums = pd.to_numeric(df[col], errors="raise")
        if nums.isna().any() or not np.isfinite(nums.to_numpy(dtype=float)).all():
            raise ValueError(f"{context}: cột '{col}' chứa giá trị thiếu hoặc không hữu hạn")
        df[col] = nums


def _select_and_sort_pima_cv(df):
    """Apply T06 selection rule (max non-baseline f1_mean) and stable display order."""
    if df.empty:
        raise ValueError("Bảng Pima CV không có dòng dữ liệu nào")
    config_rank = {variant: idx for idx, variant in enumerate(VARIANT_ORDER)}
    df = df.copy()
    df["_cfg_rank"] = df["variant"].map(lambda v: config_rank.get(str(v), 99))

    non_baseline = df[~df["is_baseline"]].sort_values(
        by=["f1_mean", "_cfg_rank"], ascending=[False, True]
    )
    if non_baseline.empty:
        raise ValueError("Không có mô hình ứng viên khác baseline cho Pima")
    selected_variant = non_baseline.iloc[0]["variant"]
    df["is_selected"] = df["variant"] == selected_variant

    df = (
        df.sort_values(
            by=["is_baseline", "f1_mean", "_cfg_rank"],
            ascending=[True, False, True],
        )
        .drop(columns=["_cfg_rank"])
        .reset_index(drop=True)
    )
    return df[PIMA_CV_COLUMNS]


def _spread_label_positions(values, min_gap, ymin, ymax):
    """Minimum-displacement centered 1D label repulsion via Pool-Adjacent-Violators."""
    n = len(values)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda idx: (float(values[idx]), idx))
    if n == 1:
        val = min(max(float(values[0]), ymin), ymax)
        return [val]

    span = ymax - ymin
    if span <= 0:
        return [float(ymin)] * n
    effective_gap = min(float(min_gap), span / (n - 1))

    # Transform y[i] - i * gap >= y[i-1] - (i-1) * gap into isotonic regression
    # on shifted targets z[i] = values[i] - i * gap, minimizing sum (y[i] - values[i])^2.
    blocks = []  # [sum_z, count]
    for rank, orig_idx in enumerate(order):
        z_val = float(values[orig_idx]) - rank * effective_gap
        blocks.append([z_val, 1])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            prev_sum, prev_cnt = blocks[-2]
            curr_sum, curr_cnt = blocks.pop()
            blocks[-1] = [prev_sum + curr_sum, prev_cnt + curr_cnt]

    pos = []
    rank = 0
    for b_sum, b_cnt in blocks:
        mean_z = b_sum / b_cnt
        for _ in range(b_cnt):
            pos.append(mean_z + rank * effective_gap)
            rank += 1

    # Shift inside [ymin, ymax] while preserving minimum spacing
    if pos[0] < ymin:
        shift = ymin - pos[0]
        pos = [p + shift for p in pos]
    if pos[-1] > ymax:
        shift = pos[-1] - ymax
        pos = [p - shift for p in pos]
    if pos[0] < ymin:
        # Tight range fallback: evenly distribute inside [ymin, ymax]
        pos = np.linspace(ymin, ymax, n).tolist()

    result = [0.0] * n
    for rank, orig_idx in enumerate(order):
        result[orig_idx] = min(max(float(pos[rank]), ymin), ymax)
    return result


def build_pima_cv_dataframe_from_t06(t06_metrics_path):
    """Read T06 metrics.csv with pandas, aggregate 5-fold Pima F1, and verify CV rows."""
    raw = pd.read_csv(t06_metrics_path)
    required_cols = {"dataset", "experiment", "variant", "split", "subset", "n", "metric", "value", "std"}
    missing_cols = required_cols - set(raw.columns)
    if missing_cols:
        raise ValueError(f"T06 metrics.csv thiếu cột: {sorted(missing_cols)}")

    pima = raw[
        (raw["dataset"] == "pima")
        & (raw["experiment"] == "ml")
        & (raw["subset"] == "all")
    ].copy()
    if pima.empty:
        raise ValueError(f"Không tìm thấy dữ liệu Pima ML trong {t06_metrics_path}")

    fold_f1 = pima[
        pima["split"].str.startswith("cv_fold_") & (pima["metric"] == "f1")
    ].copy()
    if fold_f1.empty:
        raise ValueError(f"Không tìm thấy các dòng cv_fold_* F1 cho Pima trong {t06_metrics_path}")

    fold_f1["value"] = pd.to_numeric(fold_f1["value"], errors="raise")
    grouped = (
        fold_f1.groupby("variant", sort=False)["value"]
        .agg(
            f1_mean="mean",
            f1_std=lambda s: float(np.std(s.to_numpy(dtype=float), ddof=0)),
            n_folds="count",
        )
        .reset_index()
    )
    if (grouped["n_folds"] != 5).any():
        raise ValueError("Mỗi mô hình Pima phải có đúng 5 fold trong metrics.csv")

    fold_pivot = fold_f1.pivot(index="variant", columns="split", values="value")
    expected_folds = [f"cv_fold_{idx}" for idx in range(1, 6)]
    if not set(expected_folds).issubset(set(fold_pivot.columns)):
        raise ValueError(f"Thiếu một số fold trong {t06_metrics_path}")

    cv_rows = pima[pima["split"] == "cv"].copy()
    cv_pivot = cv_rows.pivot(index="variant", columns="metric", values="value")
    cv_std_series = (
        cv_rows[cv_rows["metric"] == "f1"].set_index("variant")["std"]
        if not cv_rows.empty
        else pd.Series(dtype=float)
    )
    n_train = (
        int(cv_rows["n"].iloc[0])
        if not cv_rows.empty
        else int(fold_f1.groupby("split")["n"].first().sum())
    )

    max_diff_vs_cv = 0.0
    rows = []

    for rec in grouped.to_dict(orient="records"):
        variant = rec["variant"]
        f1_mean = float(rec["f1_mean"])
        f1_std = float(rec["f1_std"])
        if variant in cv_pivot.index and "f1" in cv_pivot.columns:
            cv_f1 = float(cv_pivot.loc[variant, "f1"])
            max_diff_vs_cv = max(max_diff_vs_cv, abs(f1_mean - cv_f1))
        if variant in cv_std_series.index and not pd.isna(cv_std_series.loc[variant]):
            max_diff_vs_cv = max(max_diff_vs_cv, abs(f1_std - float(cv_std_series.loc[variant])))

        def _cv_metric(metric_name):
            if variant in cv_pivot.index and metric_name in cv_pivot.columns:
                val = cv_pivot.loc[variant, metric_name]
                return None if pd.isna(val) else float(val)
            return None

        rows.append(
            {
                "dataset": "pima",
                "version": "v1",
                "split": "cv_5fold_train",
                "seed": 42,
                "n_train": n_train,
                "variant": variant,
                "model_name": MODEL_NAMES.get(variant, variant),
                "is_selected": False,
                "is_baseline": variant == "majority",
                "f1_mean": f1_mean,
                "f1_std": f1_std,
                "f1_fold_1": float(fold_pivot.loc[variant, "cv_fold_1"]),
                "f1_fold_2": float(fold_pivot.loc[variant, "cv_fold_2"]),
                "f1_fold_3": float(fold_pivot.loc[variant, "cv_fold_3"]),
                "f1_fold_4": float(fold_pivot.loc[variant, "cv_fold_4"]),
                "f1_fold_5": float(fold_pivot.loc[variant, "cv_fold_5"]),
                "accuracy_mean": _cv_metric("accuracy"),
                "precision_mean": _cv_metric("precision"),
                "recall_mean": _cv_metric("recall"),
                "roc_auc_mean": _cv_metric("roc_auc"),
                "tp_oof": _int_value(_cv_metric("tp")) if _cv_metric("tp") is not None else 0,
                "fp_oof": _int_value(_cv_metric("fp")) if _cv_metric("fp") is not None else 0,
                "fn_oof": _int_value(_cv_metric("fn")) if _cv_metric("fn") is not None else 0,
                "tn_oof": _int_value(_cv_metric("tn")) if _cv_metric("tn") is not None else 0,
            }
        )

    df = _select_and_sort_pima_cv(pd.DataFrame(rows))
    return df, max_diff_vs_cv


def _load_validated_pima_cv_csv(csv_path, context):
    df = pd.read_csv(csv_path)
    missing_cols = set(PIMA_CV_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"{context} thiếu cột: {sorted(missing_cols)}")
    _require_numeric_finite(
        df,
        ["seed", "n_train", "f1_mean", "f1_std", "f1_fold_1", "f1_fold_2", "f1_fold_3", "f1_fold_4", "f1_fold_5", "tp_oof", "fp_oof", "fn_oof", "tn_oof"],
        context,
    )
    df["is_baseline"] = _parse_bool_series(df["is_baseline"], "is_baseline")
    df["is_selected"] = _parse_bool_series(df["is_selected"], "is_selected")
    return _select_and_sort_pima_cv(df)


def load_pima_cv_dataframe(t06_metrics_path, committed_csv_path, explicit_csv_path=None):
    """Load Pima V1 CV table either from T06 metrics.csv or committed CSV fallback."""
    if explicit_csv_path is not None:
        source_path = Path(explicit_csv_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Không tìm thấy bảng Pima CV: {source_path}")
        df = _load_validated_pima_cv_csv(source_path, "Bảng Pima CV")
        return df, _repo_rel(source_path), None

    if t06_metrics_path is not None and Path(t06_metrics_path).exists():
        df, max_diff = build_pima_cv_dataframe_from_t06(t06_metrics_path)
        return df, _repo_rel(t06_metrics_path), max_diff

    fallback_path = Path(committed_csv_path)
    if fallback_path.exists():
        df = _load_validated_pima_cv_csv(fallback_path, "Bảng Pima CV dự phòng")
        return df, _repo_rel(fallback_path), None

    raise FileNotFoundError(
        f"Không tìm thấy nguồn Pima CV ({t06_metrics_path} hoặc {fallback_path})"
    )


def build_pima_holdout_dataframe_from_t10(t10_metrics_path):
    """Read published V1 Pima holdout counts (ML vs combined_new) from T10 metrics.csv."""
    raw = pd.read_csv(t10_metrics_path)
    required_cols = {"dataset", "experiment", "variant", "split", "subset", "n", "metric", "value"}
    missing_cols = required_cols - set(raw.columns)
    if missing_cols:
        raise ValueError(f"T10 metrics.csv thiếu cột: {sorted(missing_cols)}")

    sub = raw[
        (raw["dataset"] == "pima")
        & (raw["experiment"] == "ablation")
        & (raw["split"] == "test")
        & (raw["subset"] == "all")
        & (raw["variant"].isin(["ml", "combined_new"]))
    ].copy()
    if sub.empty:
        raise ValueError(f"Không tìm thấy kết quả ablation Pima holdout trong {t10_metrics_path}")

    sub["value"] = pd.to_numeric(sub["value"], errors="raise")
    piv = sub.pivot(index="variant", columns="metric", values="value")
    n_holdout = int(sub["n"].iloc[0])

    labels = {
        "ml": "Chỉ ML (KNN, V1)",
        "combined_new": "Kết hợp mới (ML + Luật V1)",
    }
    rows = []
    for variant in ("ml", "combined_new"):
        if variant not in piv.index:
            raise ValueError(f"Thiếu biến thể '{variant}' trong {t10_metrics_path}")
        tp = _int_value(piv.loc[variant, "tp"])
        fn = _int_value(piv.loc[variant, "fn"])
        fp = _int_value(piv.loc[variant, "fp"])
        tn = _int_value(piv.loc[variant, "tn"])
        if tp + fn + fp + tn != n_holdout:
            raise ValueError(f"Tổng TP+FN+FP+TN ({tp+fn+fp+tn}) khác n_holdout ({n_holdout})")
        rows.append(
            {
                "dataset": "pima",
                "version": "v1_locked",
                "split": "holdout_test",
                "subset": "all",
                "n_holdout": n_holdout,
                "variant": variant,
                "variant_label": labels[variant],
                "tp": tp,
                "fn": fn,
                "fp": fp,
                "tn": tn,
                "f1": float(piv.loc[variant, "f1"]),
                "recall": float(piv.loc[variant, "recall"]),
                "precision": float(piv.loc[variant, "precision"]),
                "accuracy": float(piv.loc[variant, "accuracy"]),
                "roc_auc": float(piv.loc[variant, "roc_auc"]),
                "coverage": float(piv.loc[variant, "coverage"]),
            }
        )
    return pd.DataFrame(rows)[PIMA_HOLDOUT_COLUMNS]


def _load_validated_pima_holdout_csv(csv_path, context):
    df = pd.read_csv(csv_path)
    missing_cols = set(PIMA_HOLDOUT_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"{context} thiếu cột: {sorted(missing_cols)}")
    _require_numeric_finite(
        df,
        ["n_holdout", "tp", "fn", "fp", "tn", "f1", "recall", "precision", "accuracy", "roc_auc", "coverage"],
        context,
    )
    variants = set(df["variant"].astype(str))
    for required_var in ("ml", "combined_new"):
        if required_var not in variants:
            raise ValueError(f"{context} thiếu biến thể bắt buộc '{required_var}'")
    if df["variant"].duplicated().any():
        raise ValueError(f"{context} chứa biến thể bị trùng lặp")
    for _, row in df[df["variant"].isin(["ml", "combined_new"])].iterrows():
        n_ho = _int_value(row["n_holdout"])
        total = _int_value(row["tp"]) + _int_value(row["fn"]) + _int_value(row["fp"]) + _int_value(row["tn"])
        if total != n_ho:
            raise ValueError(
                f"{context}: tổng TP+FN+FP+TN ({total}) khác n_holdout ({n_ho}) cho '{row['variant']}'"
            )
    ordered = (
        df[df["variant"].isin(["ml", "combined_new"])]
        .set_index("variant")
        .loc[["ml", "combined_new"]]
        .reset_index()
    )
    return ordered[PIMA_HOLDOUT_COLUMNS]


def load_pima_holdout_dataframe(t10_metrics_path, committed_csv_path, explicit_csv_path=None):
    """Load Pima V1 holdout counts either from T10 metrics.csv or committed CSV fallback."""
    if explicit_csv_path is not None:
        source_path = Path(explicit_csv_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Không tìm thấy bảng Pima holdout: {source_path}")
        df = _load_validated_pima_holdout_csv(source_path, "Bảng Pima holdout")
        return df, _repo_rel(source_path)

    if t10_metrics_path is not None and Path(t10_metrics_path).exists():
        df = build_pima_holdout_dataframe_from_t10(t10_metrics_path)
        return df, _repo_rel(t10_metrics_path)

    fallback_path = Path(committed_csv_path)
    if fallback_path.exists():
        df = _load_validated_pima_holdout_csv(fallback_path, "Bảng Pima holdout dự phòng")
        return df, _repo_rel(fallback_path)

    raise FileNotFoundError(
        f"Không tìm thấy nguồn Pima holdout ({t10_metrics_path} hoặc {fallback_path})"
    )


def load_cleveland_ab_dataframe(cleveland_folds_path):
    """Load Cleveland V2 5-fold paired A/B table using pandas, or return None if absent."""
    if cleveland_folds_path is None:
        return None
    path = Path(cleveland_folds_path)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    missing_cols = set(REQUIRED_CLEVELAND_FOLD_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Bảng Cleveland A/B thiếu cột: {sorted(missing_cols)}")
    if len(df) != 5:
        raise ValueError(f"Bảng Cleveland A/B phải có đúng 5 fold, nhận {len(df)}")
    _require_numeric_finite(
        df,
        ["fold", "n_val", "f1_a", "f1_b", "recall_a", "recall_b", "fp_a", "fp_b", "fn_a", "fn_b", "tp_a", "tp_b", "tn_a", "tn_b"],
        "Bảng Cleveland A/B",
    )
    if df["fold"].nunique() != 5:
        raise ValueError("Bảng Cleveland A/B chứa số fold bị trùng lặp")
    df = df.sort_values("fold").reset_index(drop=True)
    # Recompute paired deltas directly from fold columns so edits propagate cleanly
    df["delta_f1"] = df["f1_b"].astype(float) - df["f1_a"].astype(float)
    df["delta_recall"] = df["recall_b"].astype(float) - df["recall_a"].astype(float)
    return df


def _summary_json_matches_dataframe(payload, stats, tol=1e-9):
    """Ensure external summary JSON agrees with the loaded folds CSV before reusing its prose."""
    try:
        s_block = payload.get("summary") or {}
        a_block = s_block.get("cleveland_a_3f") or {}
        b_block = s_block.get("cleveland_b_4f") or {}
        a_pool = a_block.get("pooled") or {}
        b_pool = b_block.get("pooled") or {}
        checks = [
            abs(float(a_block["f1_mean"]) - stats["f1_a_mean"]) <= tol,
            abs(float(a_block["f1_std"]) - stats["f1_a_std"]) <= tol,
            abs(float(b_block["f1_mean"]) - stats["f1_b_mean"]) <= tol,
            abs(float(b_block["f1_std"]) - stats["f1_b_std"]) <= tol,
            abs(float(a_block["recall_mean"]) - stats["recall_a_mean"]) <= tol,
            abs(float(b_block["recall_mean"]) - stats["recall_b_mean"]) <= tol,
            int(a_pool["tp"]) == stats["tp_a"],
            int(a_pool["fp"]) == stats["fp_a"],
            int(a_pool["fn"]) == stats["fn_a"],
            int(a_pool["tn"]) == stats["tn_a"],
            int(b_pool["tp"]) == stats["tp_b"],
            int(b_pool["fp"]) == stats["fp_b"],
            int(b_pool["fn"]) == stats["fn_b"],
            int(b_pool["tn"]) == stats["tn_b"],
        ]
        return all(checks)
    except (KeyError, TypeError, ValueError):
        return False


def summarize_cleveland_ab(df, summary_json_path=None):
    """Compute Cleveland A/B CV means, ddof=0 stds, win/loss/tie, and pooled OOF stats."""
    f1_a = df["f1_a"].to_numpy(dtype=float)
    f1_b = df["f1_b"].to_numpy(dtype=float)
    deltas = f1_b - f1_a
    rec_a = df["recall_a"].to_numpy(dtype=float)
    rec_b = df["recall_b"].to_numpy(dtype=float)

    tp_a, fp_a, fn_a, tn_a = (
        int(df["tp_a"].sum()),
        int(df["fp_a"].sum()),
        int(df["fn_a"].sum()),
        int(df["tn_a"].sum()),
    )
    tp_b, fp_b, fn_b, tn_b = (
        int(df["tp_b"].sum()),
        int(df["fp_b"].sum()),
        int(df["fn_b"].sum()),
        int(df["tn_b"].sum()),
    )
    n_train = int(df["n_val"].sum())
    tol = 1e-12
    b_wins = int(np.sum(deltas > tol))
    b_losses = int(np.sum(deltas < -tol))
    ties = int(len(deltas) - b_wins - b_losses)

    min_idx = int(np.argmin(deltas))
    max_idx = int(np.argmax(deltas))

    f1_a_mean = float(np.mean(f1_a))
    f1_a_std = float(np.std(f1_a, ddof=0))
    f1_b_mean = float(np.mean(f1_b))
    f1_b_std = float(np.std(f1_b, ddof=0))
    mean_delta_f1 = float(np.mean(deltas))
    recall_a_mean = float(np.mean(rec_a))
    recall_b_mean = float(np.mean(rec_b))

    stats_check = {
        "f1_a_mean": f1_a_mean,
        "f1_a_std": f1_a_std,
        "f1_b_mean": f1_b_mean,
        "f1_b_std": f1_b_std,
        "recall_a_mean": recall_a_mean,
        "recall_b_mean": recall_b_mean,
        "tp_a": tp_a,
        "fp_a": fp_a,
        "fn_a": fn_a,
        "tn_a": tn_a,
        "tp_b": tp_b,
        "fp_b": fp_b,
        "fn_b": fn_b,
        "tn_b": tn_b,
    }

    summary_vi = None
    if summary_json_path is not None and Path(summary_json_path).exists():
        try:
            payload = json.loads(Path(summary_json_path).read_text(encoding="utf-8"))
            if isinstance(payload, dict) and _summary_json_matches_dataframe(payload, stats_check):
                summary_vi = payload.get("conclusion", {}).get("summary_vi")
        except (OSError, json.JSONDecodeError):
            summary_vi = None

    if not summary_vi:
        summary_vi = (
            f"Trên 5-fold CV của {n_train} mẫu train Cleveland (Gaussian NB, ngưỡng ≥ 0,5): "
            f"A đạt F1 {f1_a_mean:.4f} ± {f1_a_std:.4f}, recall trung bình {recall_a_mean:.4f} "
            f"(ngoài fold: TP={tp_a}, FP={fp_a}, FN={fn_a}, TN={tn_a}); "
            f"B (+thalach) đạt F1 {f1_b_mean:.4f} ± {f1_b_std:.4f}, recall trung bình {recall_b_mean:.4f} "
            f"(ngoài fold: TP={tp_b}, FP={fp_b}, FN={fn_b}, TN={tn_b}); "
            f"chênh lệch ghép cặp B − A là {mean_delta_f1:+.4f} ({b_wins}W/{b_losses}L/{ties}T, "
            f"dao động từng fold từ {float(deltas[min_idx]):+.4f} đến {float(deltas[max_idx]):+.4f}). "
            "thalach đòi hỏi nghiệm pháp gắng sức và kết quả chỉ áp dụng trên train/CV; "
            "chưa đưa B vào luồng suy luận website khi chưa đánh giá độc lập."
        )

    return {
        "n_train": n_train,
        "n_folds": len(df),
        "f1_a_mean": f1_a_mean,
        "f1_a_std": f1_a_std,
        "f1_b_mean": f1_b_mean,
        "f1_b_std": f1_b_std,
        "mean_delta_f1": mean_delta_f1,
        "std_delta_f1": float(np.std(deltas, ddof=0)),
        "min_delta_f1": float(deltas[min_idx]),
        "min_delta_fold": int(df.loc[min_idx, "fold"]),
        "max_delta_f1": float(deltas[max_idx]),
        "max_delta_fold": int(df.loc[max_idx, "fold"]),
        "recall_a_mean": recall_a_mean,
        "recall_b_mean": recall_b_mean,
        "mean_delta_recall": float(np.mean(rec_b - rec_a)),
        "fold_outcomes": {"b_wins": b_wins, "b_losses": b_losses, "ties": ties},
        "pooled": {
            "n": n_train,
            "tp_a": tp_a,
            "tp_b": tp_b,
            "fp_a": fp_a,
            "fp_b": fp_b,
            "fn_a": fn_a,
            "fn_b": fn_b,
            "tn_a": tn_a,
            "tn_b": tn_b,
            "delta_tp": tp_b - tp_a,
            "delta_fp": fp_b - fp_a,
            "delta_fn": fn_b - fn_a,
            "recall_a": tp_a / (tp_a + fn_a) if (tp_a + fn_a) else 0.0,
            "recall_b": tp_b / (tp_b + fn_b) if (tp_b + fn_b) else 0.0,
        },
        "conclusion_vi": summary_vi,
    }


def plot_pima_v1_model_selection(df, output_path, source_csv_rel, upstream_rel):
    """Render Figure 1: Pima V1 5-fold CV positive-class F1 ± std across all models."""
    _configure_matplotlib()
    fig, ax = plt.subplots(figsize=(9.4, 5.35), dpi=180)
    fig.subplots_adjust(left=0.255, right=0.965, top=0.755, bottom=0.165)

    ordered = df.reset_index(drop=True)
    y_pos = np.arange(len(ordered))
    means = ordered["f1_mean"].to_numpy(dtype=float)
    stds = ordered["f1_std"].to_numpy(dtype=float)

    colors = []
    edge_colors = []
    for _, row in ordered.iterrows():
        if row["is_selected"]:
            colors.append(PALETTE["brand"])
            edge_colors.append("#09483f")
        elif row["is_baseline"]:
            colors.append(PALETTE["baseline"])
            edge_colors.append("#647471")
        else:
            colors.append(PALETTE["slate"])
            edge_colors.append("#3f5960")

    ax.barh(
        y_pos,
        means,
        height=0.56,
        color=colors,
        edgecolor=edge_colors,
        linewidth=1.0,
        zorder=3,
    )

    for idx, (m_val, s_val) in enumerate(zip(means, stds)):
        if s_val > 0:
            ax.errorbar(
                m_val,
                idx,
                xerr=s_val,
                fmt="none",
                ecolor=PALETTE["ink"],
                elinewidth=1.4,
                capsize=4.0,
                capthick=1.3,
                zorder=4,
            )

    fold_cols = [f"f1_fold_{k}" for k in range(1, 6)]
    if set(fold_cols).issubset(ordered.columns):
        offsets = np.linspace(-0.15, 0.15, 5)
        for idx, row in ordered.iterrows():
            if row["is_baseline"]:
                continue
            fvals = [float(row[col]) for col in fold_cols]
            ax.scatter(
                fvals,
                np.full(5, idx) + offsets,
                s=22,
                facecolor=PALETTE["surface"],
                edgecolor=PALETTE["ink"],
                linewidth=0.9,
                alpha=0.92,
                zorder=5,
            )

    max_right = 0.0
    for idx, row in ordered.iterrows():
        m_val = float(row["f1_mean"])
        s_val = float(row["f1_std"])
        max_fold = max(float(row[c]) for c in fold_cols) if set(fold_cols).issubset(ordered.columns) else m_val
        anchor_x = max(m_val + s_val, max_fold) + 0.02
        if row["is_selected"]:
            ax.text(
                anchor_x,
                idx,
                f"{m_val:.4f} ± {s_val:.4f}  (Chọn V1)",
                va="center",
                ha="left",
                fontsize=9.1,
                fontweight="bold",
                color=PALETTE["brand"],
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": PALETTE["teal_soft"],
                    "edgecolor": PALETTE["brand"],
                    "linewidth": 0.85,
                },
                zorder=6,
            )
            max_right = max(max_right, anchor_x + 0.36)
        elif row["is_baseline"]:
            ax.text(
                0.018,
                idx,
                f"{m_val:.4f} ± {s_val:.4f}  (luôn chọn âm → TP = 0)",
                va="center",
                ha="left",
                fontsize=8.8,
                color=PALETTE["muted"],
                style="italic",
                zorder=6,
            )
        else:
            ax.text(
                anchor_x,
                idx,
                f"{m_val:.4f} ± {s_val:.4f}",
                va="center",
                ha="left",
                fontsize=9.0,
                color=PALETTE["ink"],
                zorder=6,
            )
            max_right = max(max_right, anchor_x + 0.24)

    sel_candidates = ordered[ordered["is_selected"]]
    sel_row = sel_candidates.iloc[0] if not sel_candidates.empty else ordered.iloc[0]
    sel_f1 = float(sel_row["f1_mean"])
    ax.axvline(sel_f1, color=PALETTE["brand"], linestyle="--", linewidth=1.0, alpha=0.55, zorder=2)

    y_labels = [
        VARIANT_DISPLAY_SHORT.get(row["variant"], row["model_name"])
        for _, row in ordered.iterrows()
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.5)
    ax.invert_yaxis()

    for tick_label, (_, row) in zip(ax.get_yticklabels(), ordered.iterrows()):
        if row["is_selected"]:
            tick_label.set_fontweight("bold")
            tick_label.set_color(PALETTE["brand"])

    x_upper = max(1.12, max_right + 0.03)
    ax.set_xlim(0.0, x_upper)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0.00", "0.20", "0.40", "0.60", "0.80", "1.00"], fontsize=9.2)
    ax.set_xlabel("F1 lớp dương (trung bình ± độ lệch chuẩn qua 5 fold, ngưỡng ≥ 0,5)", fontsize=9.6, labelpad=7)

    ax.grid(axis="x", color=PALETTE["grid"], linestyle="-", linewidth=0.8, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=PALETTE["brand"], edgecolor="#09483f", label="Mô hình chọn V1"),
        Patch(facecolor=PALETTE["slate"], edgecolor="#3f5960", label="Ứng viên khác"),
        Line2D([0], [0], color=PALETTE["ink"], linewidth=1.4, marker="|", markersize=8, label="±1 std (ddof=0)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["surface"], markeredgecolor=PALETTE["ink"], markersize=5.2, label="F1 từng fold (5 fold)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        ncol=4,
        frameon=True,
        facecolor=PALETTE["surface_tint"],
        edgecolor=PALETTE["grid"],
        fontsize=8.2,
        columnspacing=1.1,
        handletextpad=0.5,
    )

    n_train = int(ordered["n_train"].iloc[0])
    seed = int(ordered["seed"].iloc[0])
    source_chain = f"{upstream_rel} → {source_csv_rel}" if upstream_rel != source_csv_rel else source_csv_rel
    fig.text(
        0.03,
        0.945,
        f"Hình 1 · Chọn mô hình V1 trên Pima (5-fold CV, n = {n_train})",
        fontsize=12.6,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.03,
        0.885,
        f"Bộ dữ liệu: Pima (V1 · 3 đặc trưng: glucose, bmi, age)  |  Tập chia: 5-fold CV trên {n_train} mẫu train (seed {seed})",
        fontsize=9.0,
        color=PALETTE["muted"],
    )
    fig.text(
        0.03,
        0.03,
        f"Nguồn: {source_chain}  |  Tái tạo: {REPRODUCTION_COMMAND}",
        fontsize=7.8,
        color=PALETTE["muted"],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, metadata=PNG_METADATA)
    plt.close(fig)


def _delta_style(delta, *, good_when_positive, adverse_fg=PALETTE["crimson"], adverse_bg=PALETTE["crimson_soft"]):
    if abs(delta) <= 1e-12:
        return PALETTE["slate"], PALETTE["surface_tint"]
    is_good = (delta > 0) if good_when_positive else (delta < 0)
    if is_good:
        return PALETTE["brand"], PALETTE["teal_soft"]
    return adverse_fg, adverse_bg


def plot_pima_v1_rule_impact(df, output_path, source_csv_rel, upstream_rel):
    """Render Figure 2: Pima V1 holdout (n=154) error trade-off ML vs Combined New."""
    _configure_matplotlib()
    fig, (ax_cnt, ax_met) = plt.subplots(
        1,
        2,
        figsize=(9.8, 5.45),
        dpi=180,
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.26},
    )
    fig.subplots_adjust(left=0.075, right=0.97, top=0.735, bottom=0.165)

    by_var = df.set_index("variant")
    ml = by_var.loc["ml"]
    comb = by_var.loc["combined_new"]
    n_holdout = int(ml["n_holdout"])
    n_pos = int(ml["tp"]) + int(ml["fn"])
    n_neg = int(ml["fp"]) + int(ml["tn"])

    # Left panel: Confusion counts (FN, FP highlighted first, then TP, TN)
    categories = [
        ("FN\n(Bỏ sót dương)", int(ml["fn"]), int(comb["fn"]), False, PALETTE["crimson"], PALETTE["crimson_soft"]),
        ("FP\n(Dương giả)", int(ml["fp"]), int(comb["fp"]), False, PALETTE["crimson"], PALETTE["crimson_soft"]),
        ("TP\n(Đúng dương)", int(ml["tp"]), int(comb["tp"]), True, PALETTE["crimson"], PALETTE["crimson_soft"]),
        ("TN\n(Đúng âm)", int(ml["tn"]), int(comb["tn"]), True, PALETTE["amber"], PALETTE["amber_soft"]),
    ]
    x = np.arange(len(categories))
    width = 0.35

    ml_vals = [c[1] for c in categories]
    comb_vals = [c[2] for c in categories]
    delta_styles = [
        _delta_style(c[2] - c[1], good_when_positive=c[3], adverse_fg=c[4], adverse_bg=c[5])
        for c in categories
    ]

    # Subtle highlight zone around error pair FN & FP
    ax_cnt.axvspan(-0.48, 1.48, color=PALETTE["amber_soft"], alpha=0.35, zorder=0)

    bars_ml = ax_cnt.bar(
        x - width / 2,
        ml_vals,
        width=width,
        color=PALETTE["slate"],
        edgecolor="#3d565c",
        linewidth=0.9,
        zorder=3,
    )
    comb_colors = [fg for fg, _ in delta_styles]
    bars_comb = ax_cnt.bar(
        x + width / 2,
        comb_vals,
        width=width,
        color=comb_colors,
        edgecolor=PALETTE["ink"],
        linewidth=0.9,
        zorder=3,
    )

    max_count = max(ml_vals + comb_vals + [1])
    for bar, val in zip(bars_ml, ml_vals):
        ax_cnt.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(1.5, max_count * 0.018),
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=9.1,
            fontweight="bold",
            color=PALETTE["ink"],
            zorder=5,
        )
    for bar, val in zip(bars_comb, comb_vals):
        ax_cnt.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(1.5, max_count * 0.018),
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=9.1,
            fontweight="bold",
            color=PALETTE["ink"],
            zorder=5,
        )

    for idx, (_, ml_v, comb_v, _, _, _) in enumerate(categories):
        delta = comb_v - ml_v
        fg, bg = delta_styles[idx]
        top_y = max(ml_v, comb_v) + max(8.5, max_count * 0.105)
        ax_cnt.text(
            idx,
            top_y,
            f"{delta:+d} ca",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=fg,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": bg, "edgecolor": fg, "linewidth": 0.8},
            zorder=6,
        )

    ax_cnt.set_xticks(x)
    ax_cnt.set_xticklabels([c[0] for c in categories], fontsize=8.9)
    ax_cnt.set_ylabel(f"Số ca trên holdout Pima (n = {n_holdout})", fontsize=9.3)
    left_peak = max(ml_vals[:2] + comb_vals[:2])
    cnt_ylim = max(max_count + 24, left_peak + 48) if left_peak > max_count * 0.52 else max_count + 24
    ax_cnt.set_ylim(0, cnt_ylim)
    ax_cnt.set_title("Số đếm bảng nhầm lẫn (Holdout V1 đã khóa)", fontsize=10.1, fontweight="bold", pad=8)
    ax_cnt.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, zorder=1)
    ax_cnt.spines["top"].set_visible(False)
    ax_cnt.spines["right"].set_visible(False)

    from matplotlib.patches import Patch

    ax_cnt.legend(
        handles=[
            Patch(facecolor=PALETTE["slate"], edgecolor="#3d565c", label="Chỉ ML (KNN, V1)"),
            Patch(facecolor=PALETTE["brand"], edgecolor=PALETTE["ink"], label="Kết hợp · Cải thiện (FN↓, TP↑)"),
            Patch(facecolor=PALETTE["crimson"], edgecolor=PALETTE["ink"], label="Kết hợp · Bất lợi (FP↑ / FN↑)"),
            Patch(facecolor=PALETTE["amber"], edgecolor=PALETTE["ink"], label="Kết hợp · Giảm đúng âm (TN↓)"),
        ],
        loc="upper left",
        frameon=True,
        facecolor=PALETTE["surface"],
        edgecolor=PALETTE["grid"],
        fontsize=7.6,
    )

    # Right panel: F1, Recall, Precision comparison
    metric_specs = [
        ("F1 dương", float(ml["f1"]), float(comb["f1"])),
        ("Recall", float(ml["recall"]), float(comb["recall"])),
        ("Precision", float(ml["precision"]), float(comb["precision"])),
    ]
    xm = np.arange(len(metric_specs))
    wm = 0.34
    offset_m = 0.195
    ml_m = [m[1] for m in metric_specs]
    comb_m = [m[2] for m in metric_specs]

    ax_met.bar(xm - offset_m, ml_m, width=wm, color=PALETTE["slate"], edgecolor="#3d565c", linewidth=0.9, label="Chỉ ML", zorder=3)
    ax_met.bar(xm + offset_m, comb_m, width=wm, color=PALETTE["brand"], edgecolor="#09483f", linewidth=0.9, label="Kết hợp mới", zorder=3)

    for idx, (_, v_ml, v_comb) in enumerate(metric_specs):
        delta_m = v_comb - v_ml
        fg_m, bg_m = _delta_style(delta_m, good_when_positive=True)
        ax_met.text(idx - offset_m, v_ml + 0.018, f"{v_ml:.3f}", ha="center", va="bottom", fontsize=7.9, color=PALETTE["ink"])
        ax_met.text(idx + offset_m, v_comb + 0.018, f"{v_comb:.3f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=fg_m)
        ax_met.text(
            idx,
            max(v_ml, v_comb) + 0.095,
            f"{delta_m:+.3f}" if abs(delta_m) > 1e-12 else "0.000",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color=fg_m,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": bg_m, "edgecolor": fg_m, "linewidth": 0.7},
        )

    max_met = max(ml_m + comb_m)
    ax_met.set_xticks(xm)
    ax_met.set_xticklabels([m[0] for m in metric_specs], fontsize=8.9)
    ax_met.set_ylim(0.0, max(1.06, max_met + 0.28))
    ax_met.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_met.set_ylabel("Giá trị chỉ số (thang 0 – 1)", fontsize=9.2)
    ax_met.set_title("Chỉ số tổng hợp (ML → Kết hợp mới)", fontsize=10.1, fontweight="bold", pad=8)
    ax_met.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, zorder=1)
    ax_met.spines["top"].set_visible(False)
    ax_met.spines["right"].set_visible(False)
    ax_met.legend(loc="upper right", frameon=True, facecolor=PALETTE["surface_tint"], edgecolor=PALETTE["grid"], fontsize=7.8)

    n_covered = int(round(float(ml["coverage"]) * n_holdout))
    source_note = (
        f"docs/REVIEW.md & {source_csv_rel} (từ {upstream_rel})"
        if upstream_rel != source_csv_rel
        else f"docs/REVIEW.md & {source_csv_rel}"
    )
    fig.text(
        0.03,
        0.945,
        f"Hình 2 · Tác động của luật trên Pima V1 (Holdout đã khóa, n = {n_holdout})",
        fontsize=12.4,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.03,
        0.888,
        f"Phiên bản: V1 đã khóa (luật boolean μ > 50%, khớp {n_covered}/{n_holdout} ca)  |  Tập chia: Holdout T10 ({n_pos} dương, {n_neg} âm)  |  Gộp cũ vs mới: 0 ca đổi nhãn",
        fontsize=8.8,
        color=PALETTE["muted"],
    )
    fig.text(
        0.03,
        0.822,
        f"Đánh đổi chính trên holdout V1:  FN {int(ml['fn'])} → {int(comb['fn'])} ({int(comb['fn'])-int(ml['fn']):+d} bỏ sót)   |   FP {int(ml['fp'])} → {int(comb['fp'])} ({int(comb['fp'])-int(ml['fp']):+d} dương giả)   |   F1 {float(ml['f1']):.3f} → {float(comb['f1']):.3f}",
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["ink"],
        bbox={"boxstyle": "round,pad=0.30", "facecolor": PALETTE["surface_tint"], "edgecolor": PALETTE["spine"], "linewidth": 0.85},
    )
    fig.text(
        0.03,
        0.03,
        f"Nguồn: {source_note}  |  Tái tạo: {REPRODUCTION_COMMAND}",
        fontsize=7.3,
        color=PALETTE["muted"],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, metadata=PNG_METADATA)
    plt.close(fig)


def plot_cleveland_v2_ab_folds(df, summary, output_path, source_csv_rel):
    """Render Figure 3: Cleveland V2 paired 5-fold slope chart (A vs B) + per-fold ΔF1 & OOF summary."""
    _configure_matplotlib()
    fig, (ax_slope, ax_delta) = plt.subplots(
        1,
        2,
        figsize=(9.8, 5.65),
        dpi=180,
        gridspec_kw={"width_ratios": [1.40, 1.10], "wspace": 0.24},
    )
    fig.subplots_adjust(left=0.075, right=0.97, top=0.735, bottom=0.165)

    f1_a_vals = df["f1_a"].to_numpy(dtype=float)
    f1_b_vals = df["f1_b"].to_numpy(dtype=float)
    deltas = df["delta_f1"].to_numpy(dtype=float)
    folds = df["fold"].to_numpy(dtype=int)
    tol = 1e-12

    all_f1 = np.concatenate([f1_a_vals, f1_b_vals])
    mean_a, std_a = summary["f1_a_mean"], summary["f1_a_std"]
    mean_b, std_b = summary["f1_b_mean"], summary["f1_b_std"]
    lo_bound = min(float(np.min(all_f1)), mean_a - std_a, mean_b - std_b)
    hi_bound = max(float(np.max(all_f1)), mean_a + std_a, mean_b + std_b)
    y_min = max(0.0, min(0.42, lo_bound - 0.06))
    y_max = min(1.0, max(0.78, hi_bound + 0.06))
    if y_max - y_min < 0.22:
        mid = (y_min + y_max) / 2.0
        y_min = max(0.0, mid - 0.12)
        y_max = min(1.0, mid + 0.12)

    gain_colors = ["#0f6f62", "#0e7490", "#2563eb", "#4f46e5"]
    gain_idx = 0
    line_styles = []
    for delta in deltas:
        if delta < -tol:
            line_styles.append((PALETTE["crimson"], "--", 2.4, True, False))
        elif delta > tol:
            line_styles.append((gain_colors[gain_idx % len(gain_colors)], "-", 2.0, False, False))
            gain_idx += 1
        else:
            line_styles.append((PALETTE["slate"], ":", 1.9, False, True))

    for fold_num, ya, yb, (color, lstyle, lwidth, is_loss, _is_tie) in zip(
        folds, f1_a_vals, f1_b_vals, line_styles
    ):
        ax_slope.plot(
            [0.0, 1.0],
            [ya, yb],
            color=color,
            linewidth=lwidth,
            linestyle=lstyle,
            marker="o",
            markersize=6.2,
            markerfacecolor=color if is_loss else PALETTE["surface"],
            markeredgewidth=1.8,
            zorder=4 if is_loss else 3,
        )

    y_span = y_max - y_min
    min_gap = max(0.026, y_span * 0.075)
    pad_y = max(0.02, y_span * 0.06)
    left_label_ys = _spread_label_positions(f1_a_vals.tolist(), min_gap=min_gap, ymin=y_min + pad_y, ymax=y_max - pad_y)
    right_label_ys = _spread_label_positions(f1_b_vals.tolist(), min_gap=min_gap, ymin=y_min + pad_y, ymax=y_max - pad_y)

    for fold_num, ya, yb, ly, ry, delta, (color, _, _, is_loss, is_tie) in zip(
        folds, f1_a_vals, f1_b_vals, left_label_ys, right_label_ys, deltas, line_styles
    ):
        weight = "bold" if is_loss else "normal"
        if abs(ly - ya) > 0.004:
            ax_slope.plot([-0.03, -0.09], [ya, ly], color=color, linewidth=0.75, alpha=0.65, zorder=2)
        ax_slope.text(
            -0.11,
            ly,
            f"F{fold_num}: {ya:.4f}",
            ha="right",
            va="center",
            fontsize=8.1,
            fontweight=weight,
            color=color,
            zorder=5,
        )
        if abs(ry - yb) > 0.004:
            ax_slope.plot([1.03, 1.09], [yb, ry], color=color, linewidth=0.75, alpha=0.65, zorder=2)
        delta_txt = "0.000" if is_tie else f"{delta:+.3f}"
        ax_slope.text(
            1.11,
            ry,
            f"F{fold_num}: {yb:.4f} ({delta_txt})",
            ha="left",
            va="center",
            fontsize=8.1,
            fontweight=weight,
            color=color,
            zorder=5,
        )

    ax_slope.errorbar(
        [0.055, 0.945],
        [mean_a, mean_b],
        yerr=[std_a, std_b],
        fmt="D-",
        color=PALETTE["ink"],
        markerfacecolor=PALETTE["amber"],
        markeredgecolor=PALETTE["ink"],
        markersize=6.2,
        linewidth=1.5,
        elinewidth=1.4,
        capsize=4,
        zorder=6,
    )

    ax_slope.set_xlim(-0.58, 1.78)
    ax_slope.set_ylim(y_min, y_max)
    ax_slope.set_xticks([0.0, 1.0])
    ax_slope.set_xticklabels(
        [
            f"Variant A (V1 · 3 biến)\nMean {mean_a:.4f} ± {std_a:.4f}",
            f"Variant B (V2 · +thalach)\nMean {mean_b:.4f} ± {std_b:.4f}",
        ],
        fontsize=8.7,
        fontweight="bold",
    )
    ax_slope.set_ylabel("F1 lớp dương theo từng fold (Gaussian NB, ngưỡng ≥ 0,5)", fontsize=9.1)
    ax_slope.set_title("Ghép cặp F1 theo từng fold (A → B)", fontsize=10.1, fontweight="bold", pad=9)
    ax_slope.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, zorder=1)
    ax_slope.spines["top"].set_visible(False)
    ax_slope.spines["right"].set_visible(False)

    from matplotlib.lines import Line2D

    win_folds = [int(f) for f, d in zip(folds, deltas) if d > tol]
    loss_folds = [int(f) for f, d in zip(folds, deltas) if d < -tol]
    tie_folds = [int(f) for f, d in zip(folds, deltas) if abs(d) <= tol]
    win_label = (
        f"Fold tăng (B > A: {', '.join(f'F{f}' for f in win_folds)})"
        if win_folds
        else "Fold tăng (B > A: 0)"
    )
    loss_label = (
        f"Fold giảm (B < A: {', '.join(f'F{f}' for f in loss_folds)})"
        if loss_folds
        else "Fold giảm (B < A: 0)"
    )
    legend_handles = [
        Line2D([0], [0], color=PALETTE["brand"], linewidth=2.0, label=win_label),
        Line2D([0], [0], color=PALETTE["crimson"], linewidth=2.3, linestyle="--", label=loss_label),
    ]
    if tie_folds:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=PALETTE["slate"],
                linewidth=1.9,
                linestyle=":",
                label=f"Fold hòa (B = A: {', '.join(f'F{f}' for f in tie_folds)})",
            )
        )
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color=PALETTE["ink"],
            marker="D",
            markerfacecolor=PALETTE["amber"],
            markersize=5.4,
            linewidth=1.4,
            label="Trung bình ± std (ddof=0)",
        )
    )
    # Place legend in dedicated top band above both subplot titles so it never collides with low-F1 labels
    fig.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.858),
        ncol=len(legend_handles),
        frameon=True,
        facecolor=PALETTE["surface_tint"],
        edgecolor=PALETTE["grid"],
        fontsize=7.9,
        columnspacing=1.2,
        handletextpad=0.5,
    )

    # Right panel: Per-fold delta F1 (B - A) bars + pooled OOF FP/FN & Recall summary card
    y_pos = np.arange(len(folds))
    delta_colors = [
        PALETTE["crimson"] if d < -tol else (PALETTE["brand"] if d > tol else PALETTE["slate"])
        for d in deltas
    ]
    ax_delta.axvline(0.0, color=PALETTE["ink"], linewidth=1.0, zorder=2)
    ax_delta.barh(
        y_pos,
        deltas,
        height=0.52,
        color=delta_colors,
        edgecolor=PALETTE["ink"],
        linewidth=0.8,
        zorder=3,
    )

    max_abs_d = max(0.10, float(np.max(np.abs(deltas))) + 0.03)
    ax_delta.set_xlim(-max_abs_d - 0.038, max_abs_d + 0.048)

    for idx, d_val in enumerate(deltas):
        is_neg = d_val < -tol
        is_tie = abs(d_val) <= tol
        label_str = "0.0000" if is_tie else f"{d_val:+.4f}"
        txt_color = PALETTE["crimson"] if is_neg else (PALETTE["slate"] if is_tie else PALETTE["brand"])
        ax_delta.text(
            d_val - 0.005 if is_neg else d_val + 0.005,
            idx,
            label_str,
            ha="right" if is_neg else "left",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color=txt_color,
            zorder=5,
        )

    ax_delta.set_yticks(y_pos)
    ax_delta.set_yticklabels([f"Fold {f}" for f in folds], fontsize=8.9)
    ax_delta.invert_yaxis()
    ax_delta.set_ylim(len(folds) + 2.25, -0.65)
    ax_delta.set_xlabel("Chênh lệch ΔF1 = B − A", fontsize=9.1)
    ax_delta.set_title("Chênh lệch từng fold & tổng hợp ngoài fold", fontsize=10.1, fontweight="bold", pad=9)
    ax_delta.grid(axis="x", color=PALETTE["grid"], linewidth=0.8, zorder=1)
    ax_delta.spines["top"].set_visible(False)
    ax_delta.spines["right"].set_visible(False)

    pooled = summary["pooled"]
    outcomes = summary["fold_outcomes"]
    if std_a > tol and std_b > std_a * 1.15:
        std_note = f"std ×{std_b / std_a:.1f}"
    else:
        std_note = f"std {std_a:.3f}→{std_b:.3f}"
    if summary["min_delta_f1"] < -tol:
        worst_note = f"F{summary['min_delta_fold']} {summary['min_delta_f1']:+.4f}"
    else:
        worst_note = f"min F{summary['min_delta_fold']} {summary['min_delta_f1']:+.4f}"

    box_text = (
        f"Tổng hợp 5 fold (n = {summary['n_train']} · {summary['n_train'] * 2} dòng OOF):\n"
        f"• ΔF1 TB: {summary['mean_delta_f1']:+.4f} ({outcomes['b_wins']}W / {outcomes['b_losses']}L / {outcomes['ties']}T)\n"
        f"• Recall TB: {summary['recall_a_mean']:.4f} → {summary['recall_b_mean']:.4f} ({summary['mean_delta_recall']:+.4f})\n"
        f"• OOF: FP {pooled['fp_a']}→{pooled['fp_b']} ({pooled['delta_fp']:+d}) | FN {pooled['fn_a']}→{pooled['fn_b']} ({pooled['delta_fn']:+d})\n"
        f"• Lưu ý: {std_note}, {worst_note}; thalach cần gắng sức"
    )
    ax_delta.text(
        0.03,
        0.03,
        box_text,
        transform=ax_delta.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        color=PALETTE["ink"],
        linespacing=1.35,
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": PALETTE["surface_tint"],
            "edgecolor": PALETTE["spine"],
            "linewidth": 0.9,
        },
        zorder=6,
    )

    fig.text(
        0.03,
        0.945,
        f"Hình 3 · Mở rộng Cleveland V2: Thêm thalach trên 5-fold CV (n = {summary['n_train']} train)",
        fontsize=12.4,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.03,
        0.888,
        "Bộ dữ liệu: Cleveland (UCI #45)  |  Variant A (V1: age, bp, chol) vs Variant B (V2: +thalach)  |  Gaussian NB · Seed 42 · Holdout T10 không chạm",
        fontsize=8.8,
        color=PALETTE["muted"],
    )
    fig.text(
        0.03,
        0.03,
        f"Nguồn: {source_csv_rel} (run v2-cleveland-ab-seed42)  |  Tái tạo: {REPRODUCTION_COMMAND}",
        fontsize=7.6,
        color=PALETTE["muted"],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, metadata=PNG_METADATA)
    plt.close(fig)


def load_train_reference(labels_csv_path, missing_csv_path):
    """Read V2-01 train label & pre-imputation missing CSVs with pandas if present."""
    labels_path = Path(labels_csv_path) if labels_csv_path else None
    missing_path = Path(missing_csv_path) if missing_csv_path else None
    if not (labels_path and labels_path.exists() and missing_path and missing_path.exists()):
        return {
            "status": "missing",
            "labels_csv": _repo_rel(labels_path) if labels_path else None,
            "missing_csv": _repo_rel(missing_path) if missing_path else None,
            "labels": [],
            "missing": [],
        }

    labels_df = pd.read_csv(labels_path)
    missing_df = pd.read_csv(missing_path)

    labels_rows = []
    for row in labels_df.to_dict(orient="records"):
        labels_rows.append(
            {
                "dataset": str(row["dataset"]),
                "split": str(row["split"]),
                "schema_version": str(row["schema_version"]),
                "source_file": str(row["source_file"]),
                "n_source_rows": int(row["n_source_rows"]),
                "n_source_cols": int(row["n_source_cols"]),
                "n_features": int(row["n_features"]),
                "n_train": int(row["n_train"]),
                "label": int(row["label"]),
                "label_name": str(row["label_name"]),
                "count": int(row["count"]),
                "proportion": float(row["proportion"]),
            }
        )

    missing_rows = []
    for row in missing_df.to_dict(orient="records"):
        unit = row.get("unit")
        missing_rows.append(
            {
                "dataset": str(row["dataset"]),
                "schema_version": str(row["schema_version"]),
                "feature": str(row["feature"]),
                "source_column": str(row["source_column"]),
                "unit": None if pd.isna(unit) or str(unit) == "" else str(unit),
                "zero_sentinel_as_missing": bool(row["zero_sentinel_as_missing"]),
                "n_train": int(row["n_train"]),
                "n_non_missing": int(row["n_non_missing"]),
                "n_missing": int(row["n_missing"]),
                "n_native_missing": int(row["n_native_missing"]),
                "n_zero_sentinel": int(row["n_zero_sentinel"]),
                "missing_rate": float(row["missing_rate"]),
            }
        )

    return {
        "status": "ready",
        "labels_csv": _repo_rel(labels_path),
        "missing_csv": _repo_rel(missing_path),
        "reproduction_command": ".venv/bin/python -B -m scripts.v2_train_summary",
        "labels": labels_rows,
        "missing": missing_rows,
    }


def _describe_count_change(label, before, after):
    delta = after - before
    if delta < 0:
        return f"{label} giảm từ {before} xuống {after} ({delta:+d} ca)"
    if delta > 0:
        return f"{label} tăng từ {before} lên {after} ({delta:+d} ca)"
    return f"{label} giữ nguyên {before} (0 ca)"


def _describe_metric_change(label, before, after):
    delta = after - before
    if delta > 1e-12:
        return f"{label} tăng từ {before:.3f} lên {after:.3f}"
    if delta < -1e-12:
        return f"{label} giảm từ {before:.3f} xuống {after:.3f}"
    return f"{label} giữ nguyên {before:.3f}"


def build_all_charts(
    *,
    t06_metrics=DEFAULT_T06_METRICS,
    t10_metrics=DEFAULT_T10_METRICS,
    cleveland_folds=DEFAULT_CLEVELAND_FOLDS,
    cleveland_summary=DEFAULT_CLEVELAND_SUMMARY,
    train_labels=DEFAULT_TRAIN_LABELS,
    train_missing=DEFAULT_TRAIN_MISSING,
    charts_dir=DEFAULT_CHARTS_DIR,
    artifacts_dir=DEFAULT_ARTIFACTS_DIR,
    pima_cv_csv=None,
    pima_holdout_csv=None,
    v1_only=False,
):
    """Build reproducible Matplotlib figures, synced source CSVs, and manifest JSON."""
    charts_dir = Path(charts_dir)
    artifacts_dir = Path(artifacts_dir)
    charts_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Figure 1: Pima V1 model selection (5-fold CV)
    committed_pima_cv = DEFAULT_ARTIFACTS_DIR / PIMA_CV_FILENAME
    pima_cv_df, pima_cv_upstream, max_diff_cv = load_pima_cv_dataframe(
        t06_metrics, committed_pima_cv, explicit_csv_path=pima_cv_csv
    )
    out_pima_cv_csv = artifacts_dir / PIMA_CV_FILENAME
    pima_cv_df.to_csv(out_pima_cv_csv, index=False, lineterminator="\n")
    pima_cv_rel = _repo_rel(out_pima_cv_csv)

    fig1_path = charts_dir / FIG1_PNG
    plot_pima_v1_model_selection(pima_cv_df, fig1_path, pima_cv_rel, pima_cv_upstream)
    fig1_w, fig1_h = _png_dimensions(fig1_path)

    sel_candidates = pima_cv_df[pima_cv_df["is_selected"]]
    selected_row = sel_candidates.iloc[0] if not sel_candidates.empty else pima_cv_df.iloc[0]
    non_base_rows = pima_cv_df[~pima_cv_df["is_baseline"]].reset_index(drop=True)
    base_rows = pima_cv_df[pima_cv_df["is_baseline"]]
    fig1_highlights = [
        f"{selected_row['model_name']} dẫn đầu với F1 = {float(selected_row['f1_mean']):.4f} ± {float(selected_row['f1_std']):.4f} và được chọn cho V1.",
    ]
    if len(non_base_rows) >= 3:
        r2, r3 = non_base_rows.iloc[1], non_base_rows.iloc[2]
        std_sel = float(selected_row["f1_std"])
        std_note = (
            "nhưng dao động mạnh hơn giữa các fold."
            if float(r2["f1_std"]) > std_sel and float(r3["f1_std"]) > std_sel
            else "theo sát sau mô hình dẫn đầu trên cùng 5 fold."
        )
        fig1_highlights.append(
            f"{r2['model_name']} ({float(r2['f1_mean']):.4f} ± {float(r2['f1_std']):.4f}) và "
            f"{r3['model_name']} ({float(r3['f1_mean']):.4f} ± {float(r3['f1_std']):.4f}) đứng kế tiếp {std_note}"
        )
    if not base_rows.empty:
        brow = base_rows.iloc[0]
        fig1_highlights.append(
            f"{brow['model_name']} luôn dự đoán âm ({int(brow['tn_oof'])}/{int(brow['n_train'])} ca âm trong train) nên TP = {int(brow['tp_oof'])} và F1 lớp dương = {float(brow['f1_mean']):.4f}."
        )

    fig1_key_points = [
        {
            "variant": str(row["variant"]),
            "model_name": str(row["model_name"]),
            "is_selected": bool(row["is_selected"]),
            "is_baseline": bool(row["is_baseline"]),
            "f1_mean": float(row["f1_mean"]),
            "f1_std": float(row["f1_std"]),
            "f1_folds": [float(row[f"f1_fold_{k}"]) for k in range(1, 6)],
            "accuracy_mean": _float_or_none(row["accuracy_mean"]),
            "precision_mean": _float_or_none(row["precision_mean"]),
            "recall_mean": _float_or_none(row["recall_mean"]),
            "roc_auc_mean": _float_or_none(row["roc_auc_mean"]),
            "tp_oof": int(row["tp_oof"]),
            "fp_oof": int(row["fp_oof"]),
            "fn_oof": int(row["fn_oof"]),
            "tn_oof": int(row["tn_oof"]),
        }
        for _, row in pima_cv_df.iterrows()
    ]

    fig1_entry = {
        "id": "pima_v1_model_selection",
        "anchor_id": "figPimaV1Selection",
        "group": "v1",
        "figure_number": 1,
        "status": "ready",
        "title": "Hình 1 · Chọn mô hình V1 trên Pima",
        "dataset": "pima",
        "dataset_label": "Pima Indians Diabetes (OpenML #37)",
        "version": "V1 · 3 đặc trưng (glucose, bmi, age)",
        "split": f"5-fold CV trên {int(selected_row['n_train'])} mẫu train (seed {int(selected_row['seed'])})",
        "n_samples": int(selected_row["n_train"]),
        "seed": int(selected_row["seed"]),
        "image_filename": FIG1_PNG,
        "image_url": f"/static/charts/{FIG1_PNG}",
        "image_path": _repo_rel(fig1_path),
        "image_width": fig1_w,
        "image_height": fig1_h,
        "image_sha256": _sha256_file(fig1_path),
        "alt_text": (
            f"Hình 1: F1 lớp dương trung bình và độ lệch chuẩn qua 5 fold CV trên {int(selected_row['n_train'])} mẫu train Pima V1 "
            f"của các mô hình ứng viên và baseline lớp đa số; {selected_row['model_name']} đạt "
            f"{float(selected_row['f1_mean']):.4f} ± {float(selected_row['f1_std']):.4f} và được chọn."
        ),
        "source_csv": pima_cv_rel,
        "upstream_source": pima_cv_upstream,
        "cv_crosscheck_max_abs_diff": max_diff_cv,
        "axes_note": "Trục tung liệt kê 5 mô hình ứng viên và baseline lớp đa số; trục hoành là F1 lớp dương trung bình qua 5 fold (thang 0–1) kèm thanh sai số ±1 độ lệch chuẩn (ddof=0) và 5 chấm rời cho từng fold.",
        "legend_note": "Thanh màu xanh ngọc là mô hình được chọn cho V1 (F1 trung bình cao nhất trong nhóm khác baseline); đường nét đứt đánh dấu mốc F1 của mô hình chọn; baseline luôn dự đoán lớp âm trên Pima nên F1 lớp dương bằng 0.",
        "highlights": fig1_highlights,
        "selected_variant": str(selected_row["variant"]),
        "models": fig1_key_points,
    }

    # 2. Figure 2: Pima V1 rule impact (published holdout counts)
    committed_pima_holdout = DEFAULT_ARTIFACTS_DIR / PIMA_HOLDOUT_FILENAME
    pima_holdout_df, pima_holdout_upstream = load_pima_holdout_dataframe(
        t10_metrics, committed_pima_holdout, explicit_csv_path=pima_holdout_csv
    )
    out_pima_holdout_csv = artifacts_dir / PIMA_HOLDOUT_FILENAME
    pima_holdout_df.to_csv(out_pima_holdout_csv, index=False, lineterminator="\n")
    pima_holdout_rel = _repo_rel(out_pima_holdout_csv)

    fig2_path = charts_dir / FIG2_PNG
    plot_pima_v1_rule_impact(pima_holdout_df, fig2_path, pima_holdout_rel, pima_holdout_upstream)
    fig2_w, fig2_h = _png_dimensions(fig2_path)

    holdout_by_var = pima_holdout_df.set_index("variant")
    ml_row = holdout_by_var.loc["ml"]
    comb_row = holdout_by_var.loc["combined_new"]
    n_holdout = int(ml_row["n_holdout"])
    n_covered = int(round(float(ml_row["coverage"]) * n_holdout))

    fig2_highlights = [
        f"Trên lớp dương: {_describe_count_change('bỏ sót dương FN', int(ml_row['fn']), int(comb_row['fn']))} và {_describe_count_change('đúng dương TP', int(ml_row['tp']), int(comb_row['tp']))}.",
        f"Trên lớp âm (đánh đổi): {_describe_count_change('dương giả FP', int(ml_row['fp']), int(comb_row['fp']))} và {_describe_count_change('đúng âm TN', int(ml_row['tn']), int(comb_row['tn']))}.",
        f"{_describe_metric_change('F1 holdout', float(ml_row['f1']), float(comb_row['f1']))}; luật khớp {n_covered}/{n_holdout} ca; so riêng gộp cũ với gộp mới có 0 ca đổi nhãn. Các con số chỉ áp dụng cho bản V1 đã khóa.",
    ]

    fig2_entry = {
        "id": "pima_v1_rule_impact",
        "anchor_id": "figPimaV1RuleImpact",
        "group": "v1",
        "figure_number": 2,
        "status": "ready",
        "title": "Hình 2 · Tác động của luật trên Pima V1",
        "dataset": "pima",
        "dataset_label": "Pima Indians Diabetes (OpenML #37)",
        "version": "V1 đã khóa (luật boolean μ > 50%, tách biệt động cơ mờ liên tục hiện hành)",
        "split": f"Holdout T10 đã công bố (n = {n_holdout}: {int(ml_row['tp']) + int(ml_row['fn'])} dương, {int(ml_row['fp']) + int(ml_row['tn'])} âm)",
        "n_samples": n_holdout,
        "n_covered": n_covered,
        "image_filename": FIG2_PNG,
        "image_url": f"/static/charts/{FIG2_PNG}",
        "image_path": _repo_rel(fig2_path),
        "image_width": fig2_w,
        "image_height": fig2_h,
        "image_sha256": _sha256_file(fig2_path),
        "alt_text": (
            f"Hình 2: So sánh Chỉ ML và Kết hợp mới trên {n_holdout} ca holdout Pima V1 đã khóa; "
            f"FN {int(ml_row['fn'])} → {int(comb_row['fn'])} ({int(comb_row['fn']) - int(ml_row['fn']):+d}), "
            f"FP {int(ml_row['fp'])} → {int(comb_row['fp'])} ({int(comb_row['fp']) - int(ml_row['fp']):+d}), "
            f"F1 {float(ml_row['f1']):.3f} → {float(comb_row['f1']):.3f}."
        ),
        "source_csv": pima_holdout_rel,
        "upstream_source": pima_holdout_upstream,
        "published_reference": "docs/REVIEW.md",
        "axes_note": f"Biểu đồ trái so sánh số ca FN, FP, TP, TN trên toàn bộ {n_holdout} ca holdout Pima V1 giữa Chỉ ML (KNN) và Kết hợp mới (ML + luật); biểu đồ phải so sánh F1 lớp dương, Recall và Precision (thang 0–1).",
        "legend_note": "Cột xám là Chỉ ML (V1); cột xanh ngọc đánh dấu chiều cải thiện (FN giảm, TP tăng, F1 tăng); cột đỏ thẫm làm nổi bật chiều bất lợi (dương giả FP tăng hoặc bỏ sót tăng).",
        "highlights": fig2_highlights,
        "variants": {
            "ml": {
                "label": str(ml_row["variant_label"]),
                "tp": int(ml_row["tp"]),
                "fn": int(ml_row["fn"]),
                "fp": int(ml_row["fp"]),
                "tn": int(ml_row["tn"]),
                "f1": float(ml_row["f1"]),
                "recall": float(ml_row["recall"]),
                "precision": float(ml_row["precision"]),
                "accuracy": float(ml_row["accuracy"]),
                "roc_auc": float(ml_row["roc_auc"]),
                "coverage": float(ml_row["coverage"]),
            },
            "combined_new": {
                "label": str(comb_row["variant_label"]),
                "tp": int(comb_row["tp"]),
                "fn": int(comb_row["fn"]),
                "fp": int(comb_row["fp"]),
                "tn": int(comb_row["tn"]),
                "f1": float(comb_row["f1"]),
                "recall": float(comb_row["recall"]),
                "precision": float(comb_row["precision"]),
                "accuracy": float(comb_row["accuracy"]),
                "roc_auc": float(comb_row["roc_auc"]),
                "coverage": float(comb_row["coverage"]),
            },
            "delta": {
                "tp": int(comb_row["tp"]) - int(ml_row["tp"]),
                "fn": int(comb_row["fn"]) - int(ml_row["fn"]),
                "fp": int(comb_row["fp"]) - int(ml_row["fp"]),
                "tn": int(comb_row["tn"]) - int(ml_row["tn"]),
                "f1": float(comb_row["f1"]) - float(ml_row["f1"]),
                "recall": float(comb_row["recall"]) - float(ml_row["recall"]),
                "precision": float(comb_row["precision"]) - float(ml_row["precision"]),
                "accuracy": float(comb_row["accuracy"]) - float(ml_row["accuracy"]),
            },
        },
    }

    # 3. Figure 3: Cleveland V2 paired 5-fold A/B (graceful pending_source when absent)
    fig3_path = charts_dir / FIG3_PNG
    clev_df = None if v1_only else load_cleveland_ab_dataframe(cleveland_folds)
    if clev_df is None:
        if fig3_path.exists():
            fig3_path.unlink()
        mode = "v1_only"
        fig3_entry = {
            "id": "cleveland_v2_ab_folds",
            "anchor_id": "figClevelandV2AB",
            "group": "v2",
            "figure_number": 3,
            "status": "pending_source",
            "title": "Hình 3 · Mở rộng Cleveland V2 (+thalach)",
            "dataset": "cleveland",
            "dataset_label": "UCI Heart Disease #45 · Cleveland",
            "version": "V2 đối chứng (A: 3 đặc trưng V1 vs B: +thalach)",
            "split": "5-fold CV trên 242 mẫu train (seed 42, không chạm holdout T10)",
            "n_samples": 242,
            "image_filename": FIG3_PNG,
            "image_url": None,
            "image_path": None,
            "image_width": None,
            "image_height": None,
            "image_sha256": None,
            "alt_text": None,
            "source_csv": _repo_rel(cleveland_folds) if cleveland_folds else None,
            "upstream_source": "results/v2-cleveland-ab-seed42/metrics.csv",
            "pending_reason": (
                "Chưa có bảng kết quả 5 fold đối chứng Cleveland V2 (V2-04). "
                "Phần hình ảnh V1 (Hình 1 và Hình 2) cùng toàn bộ luồng website vẫn hoàn chỉnh và bàn giao được."
            ),
            "axes_note": "Khi có bảng 5 fold V2-04, biểu đồ nối F1 lớp dương của Variant A (3 đặc trưng) và Variant B (+thalach) trong từng fold kèm bảng FP/FN và recall.",
            "legend_note": "Trạng thái chờ nguồn hoặc chờ kết quả V2-04; không suy diễn hoặc điền số liệu chưa chạy.",
            "highlights": [],
            "summary": None,
            "folds": [],
        }
    else:
        mode = "full"
        clev_rel = _repo_rel(cleveland_folds)
        clev_summary = summarize_cleveland_ab(clev_df, summary_json_path=cleveland_summary)
        plot_cleveland_v2_ab_folds(clev_df, clev_summary, fig3_path, clev_rel)
        fig3_w, fig3_h = _png_dimensions(fig3_path)

        fold_records = []
        for row in clev_df.to_dict(orient="records"):
            delta_val = float(row["delta_f1"])
            winner = "B" if delta_val > 1e-12 else ("A" if delta_val < -1e-12 else "tie")
            fold_records.append(
                {
                    "fold": int(row["fold"]),
                    "split": str(row["split"]),
                    "n_val": int(row["n_val"]),
                    "f1_a": float(row["f1_a"]),
                    "f1_b": float(row["f1_b"]),
                    "delta_f1": delta_val,
                    "recall_a": float(row["recall_a"]),
                    "recall_b": float(row["recall_b"]),
                    "delta_recall": float(row["delta_recall"]),
                    "fp_a": int(row["fp_a"]),
                    "fp_b": int(row["fp_b"]),
                    "fn_a": int(row["fn_a"]),
                    "fn_b": int(row["fn_b"]),
                    "tp_a": int(row["tp_a"]),
                    "tp_b": int(row["tp_b"]),
                    "tn_a": int(row["tn_a"]),
                    "tn_b": int(row["tn_b"]),
                    "winner": winner,
                }
            )

        pooled = clev_summary["pooled"]
        outcomes = clev_summary["fold_outcomes"]
        loss_phrase = (
            f"đường nét đứt màu đỏ thẫm làm nổi bật chiều giảm ({outcomes['b_losses']} fold, thấp nhất ở Fold {clev_summary['min_delta_fold']}: {clev_summary['min_delta_f1']:+.4f})"
            if outcomes["b_losses"] > 0
            else "không có fold nào B giảm so với A (0 fold giảm)"
        )
        tie_phrase = f"; đường chấm xám là các fold hòa ({outcomes['ties']} fold)" if outcomes["ties"] > 0 else ""
        mean_dir = (
            "tăng" if clev_summary["mean_delta_f1"] > 1e-12
            else ("giảm" if clev_summary["mean_delta_f1"] < -1e-12 else "giữ nguyên")
        )
        adverse_fold_note = (
            f"Fold {clev_summary['min_delta_fold']} giảm {clev_summary['min_delta_f1']:.4f}"
            if outcomes["b_losses"] > 0
            else f"chênh lệch thấp nhất ở Fold {clev_summary['min_delta_fold']} ({clev_summary['min_delta_f1']:+.4f})"
        )
        fig3_entry = {
            "id": "cleveland_v2_ab_folds",
            "anchor_id": "figClevelandV2AB",
            "group": "v2",
            "figure_number": 3,
            "status": "ready",
            "title": "Hình 3 · Mở rộng Cleveland V2 (+thalach)",
            "dataset": "cleveland",
            "dataset_label": "UCI Heart Disease #45 · Cleveland",
            "version": "V2 đối chứng · A (V1: age, bp, chol) vs B (V2: +thalach)",
            "split": f"5-fold CV trên {clev_summary['n_train']} mẫu train (seed 42 · Gaussian NB · holdout T10 không chạm)",
            "n_samples": clev_summary["n_train"],
            "seed": 42,
            "image_filename": FIG3_PNG,
            "image_url": f"/static/charts/{FIG3_PNG}",
            "image_path": _repo_rel(fig3_path),
            "image_width": fig3_w,
            "image_height": fig3_h,
            "image_sha256": _sha256_file(fig3_path),
            "alt_text": (
                f"Hình 3: Biểu đồ ghép cặp 5 fold CV trên {clev_summary['n_train']} mẫu train Cleveland giữa Variant A (3 đặc trưng) "
                f"và Variant B (thêm thalach); F1 trung bình {mean_dir} từ {clev_summary['f1_a_mean']:.4f} ± {clev_summary['f1_a_std']:.4f} "
                f"sang {clev_summary['f1_b_mean']:.4f} ± {clev_summary['f1_b_std']:.4f} ({outcomes['b_wins']}W/{outcomes['b_losses']}L/{outcomes['ties']}T, "
                f"{adverse_fold_note})."
            ),
            "source_csv": clev_rel,
            "upstream_source": "results/v2-cleveland-ab-seed42/metrics.csv",
            "pending_reason": None,
            "axes_note": "Biểu đồ trái nối F1 lớp dương của Variant A (3 đặc trưng V1) sang Variant B (4 đặc trưng + thalach) trong cùng mỗi fold (Gaussian NB, ngưỡng ≥ 0,5) cùng điểm kim cương trung bình ± std; biểu đồ phải vẽ chênh lệch ΔF1 = B − A từng fold và tóm tắt ngoài fold.",
            "legend_note": f"Đường liền màu xanh là các fold B vượt A ({outcomes['b_wins']} fold); {loss_phrase}{tie_phrase}; điểm kim cương hổ phách là trung bình ± độ lệch chuẩn qua 5 fold.",
            "highlights": [
                f"F1 trung bình {mean_dir} từ {clev_summary['f1_a_mean']:.4f} ± {clev_summary['f1_a_std']:.4f} (A) sang {clev_summary['f1_b_mean']:.4f} ± {clev_summary['f1_b_std']:.4f} (B), ΔF1 = {clev_summary['mean_delta_f1']:+.4f}.",
                f"Tổng hợp ngoài fold ({clev_summary['n_train']} ca): Recall trung bình {clev_summary['recall_a_mean']:.4f} → {clev_summary['recall_b_mean']:.4f}, FN {pooled['fn_a']} → {pooled['fn_b']} ({pooled['delta_fn']:+d} ca), FP {pooled['fp_a']} → {pooled['fp_b']} ({pooled['delta_fp']:+d} ca).",
                f"Chiều bất lợi & giới hạn: {outcomes['b_wins']} fold tăng / {outcomes['b_losses']} fold giảm / {outcomes['ties']} fold hòa ({adverse_fold_note}), độ lệch chuẩn F1 từ {clev_summary['f1_a_std']:.4f} sang {clev_summary['f1_b_std']:.4f}, và thalach cần nghiệm pháp gắng sức → chưa đưa vào luồng suy luận website khi chưa đánh giá độc lập.",
            ],
            "summary": clev_summary,
            "folds": fold_records,
        }

    train_ref = load_train_reference(train_labels, train_missing)

    manifest = {
        "task": "V2-05",
        "mode": mode,
        "reproduction_command": REPRODUCTION_COMMAND,
        "libraries": {
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "figures": [fig1_entry, fig2_entry, fig3_entry],
        "train_data_reference": train_ref,
    }

    manifest_path = artifacts_dir / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate V2-05 Matplotlib charts, source CSVs, and manifest JSON using pandas."
    )
    parser.add_argument(
        "--t06-metrics",
        type=Path,
        default=DEFAULT_T06_METRICS,
        help="Path to V1 T06 CV metrics.csv (falls back to committed v2_pima_v1_cv_models.csv if absent).",
    )
    parser.add_argument(
        "--t10-metrics",
        type=Path,
        default=DEFAULT_T10_METRICS,
        help="Path to V1 T10 holdout metrics.csv (falls back to committed v2_pima_v1_holdout_counts.csv if absent).",
    )
    parser.add_argument(
        "--pima-cv-csv",
        type=Path,
        default=None,
        help="Explicit tidy Pima V1 CV CSV to read directly instead of T06 metrics.csv.",
    )
    parser.add_argument(
        "--pima-holdout-csv",
        type=Path,
        default=None,
        help="Explicit tidy Pima V1 holdout counts CSV to read directly instead of T10 metrics.csv.",
    )
    parser.add_argument(
        "--cleveland-folds",
        type=str,
        default=str(DEFAULT_CLEVELAND_FOLDS),
        help="Path to V2-04 Cleveland 5-fold A/B CSV. Missing path or 'none' triggers graceful V1-only mode.",
    )
    parser.add_argument(
        "--cleveland-summary",
        type=Path,
        default=DEFAULT_CLEVELAND_SUMMARY,
        help="Optional V2-04 Cleveland summary JSON for Vietnamese conclusion text.",
    )
    parser.add_argument(
        "--train-labels",
        type=Path,
        default=DEFAULT_TRAIN_LABELS,
        help="Path to V2-01 train label counts CSV.",
    )
    parser.add_argument(
        "--train-missing",
        type=Path,
        default=DEFAULT_TRAIN_MISSING,
        help="Path to V2-01 train pre-imputation missing counts CSV.",
    )
    parser.add_argument(
        "--charts-dir",
        type=Path,
        default=DEFAULT_CHARTS_DIR,
        help="Output directory for generated Matplotlib PNG files.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Output directory for synced source CSVs and v2_charts_manifest.json.",
    )
    parser.add_argument(
        "--v1-only",
        action="store_true",
        help="Force V1-only mode (skip Figure 3 and mark Cleveland V2 as pending_source).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cleveland_arg = (args.cleveland_folds or "").strip()
    cleveland_path = None if (args.v1_only or not cleveland_arg or cleveland_arg.lower() == "none") else Path(cleveland_arg)

    manifest = build_all_charts(
        t06_metrics=args.t06_metrics,
        t10_metrics=args.t10_metrics,
        cleveland_folds=cleveland_path,
        cleveland_summary=args.cleveland_summary,
        train_labels=args.train_labels,
        train_missing=args.train_missing,
        charts_dir=args.charts_dir,
        artifacts_dir=args.artifacts_dir,
        pima_cv_csv=args.pima_cv_csv,
        pima_holdout_csv=args.pima_holdout_csv,
        v1_only=args.v1_only,
    )
    ready = [f["id"] for f in manifest["figures"] if f["status"] == "ready"]
    pending = [f["id"] for f in manifest["figures"] if f["status"] != "ready"]
    print(
        f"V2-05 charts built (mode={manifest['mode']}): "
        f"ready={ready}, pending={pending}, "
        f"manifest={args.artifacts_dir / MANIFEST_FILENAME}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
