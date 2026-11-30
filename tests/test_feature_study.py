"""Unit and leakage-invariance tests for scripts/feature_study.py."""

import csv
import hashlib
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

from medical_expert.ml.metrics import binary_metrics
from scripts.feature_study import (
    ALL_DATASETS,
    SCHEMAS,
    count_complete_cases,
    discretize_for_mrmr,
    encode,
    evaluate_v1_rules,
    load_development_dataset,
    mutual_information,
    reconstruct,
    reproduce_t06_ilpd_milestone,
    reproduce_t09_milestone,
    run_rq1_pca,
    run_rq2_features,
    run_rq3_ilpd,
    run_rq3_rules,
    run_study,
    select_mrmr,
    select_sensitivity_threshold,
    train_reconstruction_sse,
    validate_folds,
)
from scripts.train import ROOT, manifests, read_json


def _make_five_fold_split(dataset: str, n_dev: int, test_ids: list[str], source_sha: str) -> dict:
    train_ids = [f"{dataset}:{i:04d}" for i in range(1, n_dev + 1)]
    folds = []
    for f in range(1, 6):
        val_ids = [sid for idx, sid in enumerate(train_ids) if idx % 5 == (f - 1)]
        val_set = set(val_ids)
        folds.append(
            {
                "fold": f,
                "train_ids": [sid for sid in train_ids if sid not in val_set],
                "validation_ids": val_ids,
            }
        )
    return {
        "dataset": dataset,
        "source_sha256": source_sha,
        "feature_order": list(SCHEMAS[dataset][1]),
        "seed": 42,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "folds": folds,
    }


def _synthetic_pima_fixture(n_dev: int = 50, n_test: int = 10):
    rng = np.random.default_rng(123)
    lines = [
        "@relation pima_diabetes",
        "@attribute preg real",
        "@attribute plas real",
        "@attribute pres real",
        "@attribute skin real",
        "@attribute insu real",
        "@attribute mass real",
        "@attribute pedi real",
        "@attribute age real",
        "@attribute class {tested_negative, tested_positive}",
        "@data",
    ]
    for i in range(n_dev):
        y = 1 if (i % 3 == 0) else 0
        preg = 0 if i % 4 == 0 else int(rng.integers(1, 8))
        plas = 0.0 if i == 2 else float(round((145 if y else 102) + rng.normal(0, 12), 1))
        pres = float(round(72 + rng.normal(0, 8), 1))
        skin = 0.0 if i % 5 == 0 else float(round(28 + rng.normal(0, 5), 1))
        insu = 0.0 if i % 2 == 0 else float(round(115 + rng.normal(0, 20), 1))
        mass = 0.0 if i == 7 else float(round((33 if y else 25) + rng.normal(0, 3), 1))
        pedi = float(round(0.45 + abs(rng.normal(0, 0.2)), 3))
        age = int((46 if y else 28) + rng.integers(0, 10))
        label = "tested_positive" if y else "tested_negative"
        lines.append(f"{preg},{plas},{pres},{skin},{insu},{mass},{pedi},{age},{label}")
    # Deliberately corrupt holdout rows to prove holdout lines are never parsed
    test_ids = []
    for j in range(n_test):
        test_ids.append(f"pima:{n_dev + j + 1:04d}")
        lines.append("CORRUPT_HOLDOUT_ROW_MUST_NOT_BE_PARSED")
    content = ("\n".join(lines) + "\n").encode("utf-8")
    return content, _make_five_fold_split("pima", n_dev, test_ids, hashlib.sha256(content).hexdigest())


def _synthetic_ilpd_fixture(n_dev: int = 50):
    rng = np.random.default_rng(456)
    lines = []
    for i in range(n_dev):
        y = 1 if (i % 4 != 0) else 0  # 75% positive, balanced across 5 folds
        age = int((50 if y else 34) + rng.integers(0, 12))
        gender = "Male" if i % 2 == 0 else "Female"
        tb = float(round((2.6 if y else 0.8) + abs(rng.normal(0, 0.4)), 2))
        db = float(round(tb * 0.45 + abs(rng.normal(0, 0.1)), 2))
        alk = int((260 if y else 170) + rng.integers(0, 40))
        sgpt = int((65 if y else 24) + rng.integers(0, 15))
        sgot = int((70 if y else 25) + rng.integers(0, 15))
        tp = float(round(6.6 + rng.normal(0, 0.5), 2))
        alb = float(round((2.8 if y else 3.8) + rng.normal(0, 0.3), 2))
        ag = "" if i == 3 else float(round(0.95 + rng.normal(0, 0.15), 2))
        sel = "1" if y else "2"
        lines.append(f"{age},{gender},{tb},{db},{alk},{sgpt},{sgot},{tp},{alb},{ag},{sel}")
    test_ids = [f"ilpd:{n_dev + 1:04d}"]
    lines.append("CORRUPT_HOLDOUT_ILPD")
    content = ("\n".join(lines) + "\n").encode("utf-8")
    return content, _make_five_fold_split("ilpd", n_dev, test_ids, hashlib.sha256(content).hexdigest())


class FeatureStudyTests(unittest.TestCase):
    def test_sensitivity_threshold_handles_ties_and_ceil_rank(self):
        # 10 positives: ceil(0.75 * 10) = 8th highest positive score
        y_true = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0])
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.6, 0.5, 0.4, 0.4, 0.4, 0.1, 0.85, 0.4, 0.4, 0.2])
        thr = select_sensitivity_threshold(y_true, scores, 0.75)
        self.assertEqual(thr, 0.4)
        preds = (scores >= thr).astype(int)
        # All 3 positives tied at 0.4 and both negatives tied at 0.4 must be predicted positive
        self.assertEqual(int(np.sum((y_true == 1) & (preds == 1))), 9)
        self.assertEqual(int(np.sum((y_true == 0) & (preds == 1))), 3)

        # Single positive and all-tied scores edge case
        y_tie = np.array([1, 1, 1, 0, 0])
        s_tie = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
        self.assertEqual(select_sensitivity_threshold(y_tie, s_tie, 0.75), 0.5)

    def test_train_reconstruction_sse_matches_explicit_reconstruct(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(60, 12))
        x = x - x.mean(axis=0)
        total_ss = float(np.sum(x ** 2))
        for selected in (np.array([0, 1, 2]), np.array([0, 1, 2, 3, 4, 5])):
            est = reconstruct(x, x, selected)
            explicit_sse = float(np.sum((x - est) ** 2))
            fast_sse = train_reconstruction_sse(x, selected, total_ss)
            self.assertAlmostEqual(fast_sse, explicit_sse, places=10)

    def test_pima_zero_sentinels_and_holdout_skip(self):
        content, split = _synthetic_pima_fixture(n_dev=50, n_test=5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "diabetes.arff"
            path.write_bytes(content)
            ids, rows, y, names, _, label_source = load_development_dataset(path, "pima", split, t06_dir=None)
        self.assertEqual(label_source, "source_filtered")
        self.assertEqual(len(ids), 50)
        self.assertEqual(len(y), 50)
        # preg == 0 at row 0 must remain 0.0 (not None)
        self.assertEqual(rows[0, names.index("preg")], 0.0)
        # plas == 0 at row 2, mass == 0 at row 7, insu == 0 at even rows must be None
        self.assertIsNone(rows[2, names.index("plas")])
        self.assertIsNone(rows[7, names.index("mass")])
        self.assertIsNone(rows[0, names.index("insu")])
        # Complete-case count for (plas, mass, age): 50 - 2 = 48
        comp_n, comp_rate = count_complete_cases(
            rows,
            list(range(50)),
            (names.index("plas"), names.index("mass"), names.index("age")),
        )
        self.assertEqual(comp_n, 48)
        self.assertAlmostEqual(comp_rate, 48 / 50)

    def test_eval_fold_label_mutation_invariance_zero_leakage(self):
        """Flipping labels of fold 1 must not change fold 1's selected features, PCA axes,
        calibrated thresholds, or predicted scores across RQ2, RQ1, RQ3 rules, and RQ3 ILPD."""
        lock = read_json(ROOT / "manifests/t10_lock.json")

        # 1. Pima fixture: RQ2, RQ1, RQ3 rules
        pima_bytes, pima_split = _synthetic_pima_fixture(n_dev=50)
        with tempfile.TemporaryDirectory() as tmp:
            pima_path = Path(tmp) / "diabetes.arff"
            pima_path.write_bytes(pima_bytes)
            ids, rows, y, names, cats, _ = load_development_dataset(pima_path, "pima", pima_split)
        folds = validate_folds(pima_split, ids)
        fold1_idx = folds[0][2]
        y_mut = y.copy()
        y_mut[fold1_idx] = 1 - y_mut[fold1_idx]

        # RQ2 invariance
        _, pred_a, det_a, _ = run_rq2_features("pima", ids, rows, y, names, cats, folds)
        _, pred_b, det_b, _ = run_rq2_features("pima", ids, rows, y_mut, names, cats, folds)
        fold1_ids = {ids[i] for i in fold1_idx}
        for variant in ("current_3", "recon_best_3", "mrmr_3", "pima_insulin_3"):
            da = next(d for d in det_a if d["variant"] == variant and d["fold"] == 1)
            db = next(d for d in det_b if d["variant"] == variant and d["fold"] == 1)
            self.assertEqual(da["selected_features"], db["selected_features"])
            sa = {r[1]: r[7] for r in pred_a if r[4] == variant and r[1] in fold1_ids}
            sb = {r[1]: r[7] for r in pred_b if r[4] == variant and r[1] in fold1_ids}
            self.assertEqual(sa, sb)

        # RQ1 PCA invariance
        _, pred_a, det_a, _ = run_rq1_pca("pima", ids, rows, y, names, cats, folds)
        _, pred_b, det_b, _ = run_rq1_pca("pima", ids, rows, y_mut, names, cats, folds)
        for variant in ("full_features", "pca_var_50", "pca_var_70", "pca_var_85", "pca_var_95"):
            da = next(d for d in det_a if d["variant"] == variant and d["fold"] == 1)
            db = next(d for d in det_b if d["variant"] == variant and d["fold"] == 1)
            self.assertEqual(da["n_components"], db["n_components"])
            self.assertAlmostEqual(da["achieved_variance"], db["achieved_variance"], places=12)
            sa = {r[1]: r[7] for r in pred_a if r[4] == variant and r[1] in fold1_ids}
            sb = {r[1]: r[7] for r in pred_b if r[4] == variant and r[1] in fold1_ids}
            self.assertEqual(sa, sb)

        # RQ3 rules invariance (eval=1 uses cal=2 and train={3,4,5}, never fold 1 labels)
        _, pred_a, det_a, _ = run_rq3_rules("pima", ids, rows, y, names, folds, lock)
        _, pred_b, det_b, _ = run_rq3_rules("pima", ids, rows, y_mut, names, folds, lock)
        for variant in ("ml_t05", "combined_new_t05", "ml_target75", "combined_new_target75"):
            da = next(d for d in det_a if d["variant"] == variant and d["fold"] == 1)
            db = next(d for d in det_b if d["variant"] == variant and d["fold"] == 1)
            self.assertEqual(da["threshold"], db["threshold"])
            sa = {r[1]: r[7] for r in pred_a if r[4] == variant and r[1] in fold1_ids}
            sb = {r[1]: r[7] for r in pred_b if r[4] == variant and r[1] in fold1_ids}
            self.assertEqual(sa, sb)

        # 2. ILPD fixture: RQ3 ILPD invariance
        ilpd_bytes, ilpd_split = _synthetic_ilpd_fixture(n_dev=50)
        with tempfile.TemporaryDirectory() as tmp:
            ilpd_path = Path(tmp) / "Indian Liver Patient Dataset (ILPD).csv"
            ilpd_path.write_bytes(ilpd_bytes)
            ids_i, rows_i, y_i, names_i, cats_i, _ = load_development_dataset(ilpd_path, "ilpd", ilpd_split)
        folds_i = validate_folds(ilpd_split, ids_i)
        fold1_idx_i = folds_i[0][2]
        y_i_mut = y_i.copy()
        y_i_mut[fold1_idx_i] = 1 - y_i_mut[fold1_idx_i]
        fold1_ids_i = {ids_i[k] for k in fold1_idx_i}

        _, pred_a, det_a, _ = run_rq3_ilpd(ids_i, rows_i, y_i, names_i, cats_i, folds_i)
        _, pred_b, det_b, _ = run_rq3_ilpd(ids_i, rows_i, y_i_mut, names_i, cats_i, folds_i)
        for variant in ("ilpd_current_3_t05", "ilpd_mrmr_3_t05", "ilpd_current_3_target90", "ilpd_mrmr_3_target90"):
            da = next(d for d in det_a if d["variant"] == variant and d["fold"] == 1)
            db = next(d for d in det_b if d["variant"] == variant and d["fold"] == 1)
            self.assertEqual(da["selected_features"], db["selected_features"])
            self.assertEqual(da["threshold"], db["threshold"])
            sa = {r[1]: r[7] for r in pred_a if r[4] == variant and r[1] in fold1_ids_i}
            sb = {r[1]: r[7] for r in pred_b if r[4] == variant and r[1] in fold1_ids_i}
            self.assertEqual(sa, sb)

    def test_v1_locked_rules_boolean_boundaries(self):
        lock = read_json(ROOT / "manifests/t10_lock.json")
        # Cleveland: ramp [180, 220] -> at 200 membership == 0.5 (strictly > 0.5 is False)
        self.assertEqual(evaluate_v1_rules(lock, "cleveland", {"age": 55, "bp": 120, "chol": 200}), (False, []))
        self.assertEqual(evaluate_v1_rules(lock, "cleveland", {"age": 55, "bp": 120, "chol": 201}), (True, [0.55]))
        self.assertEqual(evaluate_v1_rules(lock, "cleveland", {"age": 55, "bp": 120, "chol": None}), (False, []))
        # Pima: age between [35, 70], bmi_elevated ramp [23, 27] (>25), bmi_higher ramp [28, 32] (>30)
        self.assertEqual(evaluate_v1_rules(lock, "pima", {"glucose": 100, "bmi": 25.0, "age": 40}), (False, []))
        self.assertEqual(evaluate_v1_rules(lock, "pima", {"glucose": 100, "bmi": 26.0, "age": 40}), (True, [0.5]))
        self.assertEqual(evaluate_v1_rules(lock, "pima", {"glucose": 100, "bmi": 31.0, "age": 40}), (True, [0.5, 0.55]))
        self.assertEqual(evaluate_v1_rules(lock, "pima", {"glucose": 100, "bmi": 31.0, "age": 71}), (False, []))
        self.assertEqual(evaluate_v1_rules(lock, "pima", {"glucose": 100, "bmi": None, "age": 40}), (False, []))

    def test_mrmr_mutual_information_basic(self):
        # x0 is strongly informative (not identical to y); x1 is an exact duplicate of x0;
        # x2 is independent of x0 while still informative about y -> mRMR must prefer x2 over x1.
        y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        x0 = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0])
        x1 = x0.copy()
        x2 = np.array([0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1])
        x_const = np.ones_like(y)
        self.assertAlmostEqual(mutual_information(y, y), 1.0, places=12)
        self.assertAlmostEqual(mutual_information(x_const, y), 0.0, places=12)
        self.assertGreater(mutual_information(x0, y), mutual_information(x2, y))
        disc = np.column_stack([x0, x1, x2, x_const])
        self.assertEqual(select_mrmr(disc, y, k=2), (0, 2))

    def test_end_to_end_reproducibility_and_prediction_metric_consistency(self):
        pima_bytes, pima_split = _synthetic_pima_fixture(n_dev=50)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pima_path = tmp_path / "diabetes.arff"
            pima_path.write_bytes(pima_bytes)
            out1 = tmp_path / "run1"
            out2 = tmp_path / "run2"
            for out in (out1, out2):
                run_study(
                    stage="all",
                    datasets=("pima",),
                    source_paths={"pima": pima_path},
                    output=out,
                    t06_dir=None,
                    t09_dir=None,
                    split_manifests={"pima": pima_split},
                )
            for fname in ("metrics.csv", "predictions.csv", "fold_details.csv"):
                self.assertEqual((out1 / fname).read_bytes(), (out2 / fname).read_bytes())
            self.assertTrue((out1 / "pca_roc_auc.png").exists())
            self._verify_run_consistency(out1, {"pima": pima_split})

    def test_historical_milestones_match_spec(self):
        t09_dir = ROOT / "results/t09-validation-seed42"
        if (t09_dir / "predictions.csv").exists():
            t09 = reproduce_t09_milestone(t09_dir)
            self.assertEqual(t09["datasets"]["cleveland"]["ml_at_0_5"], {"tp": 62, "fp": 38})
            self.assertEqual(t09["datasets"]["cleveland"]["combined_new_at_0_5"], {"tp": 77, "fp": 54})
            self.assertEqual(t09["datasets"]["cleveland"]["ml_at_combined_recall"]["tp"], 77)
            self.assertEqual(t09["datasets"]["cleveland"]["ml_at_combined_recall"]["fp"], 52)
            self.assertEqual(t09["datasets"]["pima"]["ml_at_0_5"], {"tp": 138, "fp": 62})
            self.assertEqual(t09["datasets"]["pima"]["combined_new_at_0_5"], {"tp": 166, "fp": 119})
            self.assertEqual(t09["datasets"]["pima"]["ml_at_combined_recall"]["tp"], 170)
            self.assertEqual(t09["datasets"]["pima"]["ml_at_combined_recall"]["fp"], 114)
        t06_dir = ROOT / "results/t06-cv-seed42"
        if (t06_dir / "predictions.csv").exists():
            ilpd = reproduce_t06_ilpd_milestone(t06_dir)
            self.assertEqual((ilpd["tp"], ilpd["n_pos"]), (293, 325))
            self.assertEqual((ilpd["fp"], ilpd["n_neg"]), (96, 131))

    def test_generated_study_outputs_if_present(self):
        splits = manifests()
        for run_name in ("feature-study-pima-v1", "feature-study-all-v1"):
            run_dir = ROOT / "results" / run_name
            if (run_dir / "predictions.csv").exists():
                self._verify_run_consistency(run_dir, splits)

    def _verify_run_consistency(self, run_dir: Path, splits: dict):
        with (run_dir / "predictions.csv").open(encoding="utf-8", newline="") as stream:
            preds = list(csv.DictReader(stream))
        with (run_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
            metrics = list(csv.DictReader(stream))
        grouped = defaultdict(list)
        for row in preds:
            self.assertEqual(row["split"], "validation")
            grouped[(row["dataset"], row["experiment"], row["variant"])].append(row)

        by_ds_ids = defaultdict(set)
        for (ds, exp, var), rows in grouped.items():
            ids = [r["sample_id"] for r in rows]
            expected_ids = set(splits[ds]["train_ids"])
            self.assertEqual(len(ids), len(expected_ids), f"{ds}/{exp}/{var}: expected 1 OOF prediction per train ID")
            self.assertEqual(set(ids), expected_ids)
            by_ds_ids[ds].add(frozenset(ids))

            y_true = [int(r["y_true"]) for r in rows]
            y_pred = [int(r["y_pred"]) for r in rows]
            scores = [float(r["score"]) for r in rows]
            recomputed, _ = binary_metrics(y_true, y_pred, scores)

            # Check pooled counts match cv and oof_pooled rows in metrics.csv
            metric_lookup = {
                (r["split"], r["metric"]): float(r["value"])
                for r in metrics
                if r["dataset"] == ds and r["experiment"] == exp and r["variant"] == var and r["value"] != ""
            }
            for count_key in ("tp", "fp", "fn", "tn"):
                self.assertEqual(int(metric_lookup[("cv", count_key)]), recomputed[count_key])
                self.assertEqual(int(metric_lookup[("oof_pooled", count_key)]), recomputed[count_key])
            self.assertAlmostEqual(metric_lookup[("oof_pooled", "recall")], recomputed["recall"], places=10)
            self.assertAlmostEqual(metric_lookup[("oof_pooled", "roc_auc")], recomputed["roc_auc"], places=10)

        for ds, id_sets in by_ds_ids.items():
            self.assertEqual(len(id_sets), 1, f"{ds}: ID sets differ across variants")


if __name__ == "__main__":
    unittest.main()
