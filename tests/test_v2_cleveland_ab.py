"""Unit tests for V2-04 Cleveland A/B 5-fold CV experiment using synthetic fixtures only."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from medical_expert.ml.metrics import aggregate_metrics, binary_metrics
from medical_expert.ml.runtime import CONFIG
from scripts import v2_cleveland_ab as ab


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _five_fold_manifest(sha256_hex, train_ids, test_ids, *, seed=42, feature_order=("age", "bp", "chol")):
    """Build a deterministic stratified-like 5-fold manifest over synthetic IDs."""
    buckets = [[] for _ in range(5)]
    for idx, sample_id in enumerate(train_ids):
        buckets[idx % 5].append(sample_id)
    folds = []
    for fold_num, val_ids in enumerate(buckets, 1):
        val_set = set(val_ids)
        folds.append(
            {
                "fold": fold_num,
                "train_ids": [sid for sid in train_ids if sid not in val_set],
                "validation_ids": sorted(val_ids),
            }
        )
    return {
        "dataset": "cleveland",
        "source_sha256": sha256_hex,
        "feature_order": list(feature_order),
        "seed": seed,
        "train_ids": list(train_ids),
        "test_ids": list(test_ids),
        "folds": folds,
    }


def _t03_manifest(sha256_hex, *, verified_sha=None):
    return {
        "cleveland": {
            "dataset": "cleveland",
            "source": {
                "sha256": sha256_hex,
                "verified_sha256": verified_sha or sha256_hex,
                "matches_verified_release": True,
            },
        }
    }


def _t10_lock(
    sha256_hex,
    *,
    split_manifest_sha=None,
    seed=42,
    threshold=0.5,
    selected_model="gaussian_nb",
    feature_schema=None,
):
    payload = {
        "run_id": "t10-test-seed42",
        "seed": seed,
        "threshold": threshold,
        "model_configs": CONFIG,
        "selected": {"cleveland": selected_model},
        "feature_schema": {
            "cleveland": feature_schema
            if feature_schema is not None
            else {"age": "years", "bp": "mmHg", "chol": "mg/dL"}
        },
        "source_sha256": {"cleveland": sha256_hex},
    }
    if split_manifest_sha is not None:
        payload["method_sha256"] = {"docs/t04_split_manifest.json": split_manifest_sha}
    return payload


def _build_t06_metrics_from_summary(path, summary_payload):
    """Materialize a T06-format metrics.csv matching synthetic Variant A for baseline gate tests."""
    rows = []
    for fold in summary_payload["folds"]:
        rows.append(
            (
                "cleveland",
                "ml",
                "gaussian_nb",
                fold["split"],
                "all",
                fold["n_val"],
                "f1",
                fold["f1_a"],
                None,
            )
        )
    a_stats = summary_payload["summary"][ab.VARIANT_A]
    rows.append(
        (
            "cleveland",
            "ml",
            "gaussian_nb",
            "cv",
            "all",
            summary_payload["n_train"],
            "f1",
            a_stats["f1_mean"],
            a_stats["f1_std"],
        )
    )
    ab._write_csv(path, ab.METRIC_FIELDS, rows)


class V2ClevelandABTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)

    def _synthetic_train_rows(self, *, perturb_fold1_val=False, include_missing=False):
        """Return 20 synthetic Cleveland rows (10 negative, 10 positive) with balanced 5-fold buckets.

        Indices 0..19 map to buckets idx % 5. Putting negatives at even indices 0,2,4,6,8,10,12,14,16,18
        and positives at odd indices 1,3,5,7,9,11,13,15,17,19 gives 2 negatives + 2 positives per fold.
        """
        specs = [
            # (age, bp, chol, thalach, num) — alternating 0 and 1..4 so every fold has 2 neg + 2 pos
            (42, 118, 195, 178, 0),  # idx 0 -> fold 1
            (61, 148, 268, 128, 1),  # idx 1 -> fold 2
            (45, 122, 205, 172, 0),  # idx 2 -> fold 3
            (64, 152, 275, 122, 2),  # idx 3 -> fold 4
            (40, 115, 190, 180, 0),  # idx 4 -> fold 5
            (59, 142, 255, 134, 3),  # idx 5 -> fold 1
            (47, 126, 212, 168, 0),  # idx 6 -> fold 2
            (66, 156, 282, 118, 4),  # idx 7 -> fold 3
            (44, 120, 200, 174, 0),  # idx 8 -> fold 4
            (62, 146, 262, 130, 1),  # idx 9 -> fold 5
            (53, 134, 232, 162, 0),  # idx 10 -> fold 1
            (54, 136, 238, 140, 2),  # idx 11 -> fold 2
            (51, 130, 224, 165, 0),  # idx 12 -> fold 3
            (56, 140, 248, 136, 3),  # idx 13 -> fold 4
            (49, 128, 218, 170, 0),  # idx 14 -> fold 5
            (58, 138, 245, 132, 1),  # idx 15 -> fold 1
            (52, 132, 228, 160, 0),  # idx 16 -> fold 2
            (60, 144, 258, 126, 2),  # idx 17 -> fold 3
            (46, 124, 208, 169, 0),  # idx 18 -> fold 4
            (63, 150, 270, 124, 4),  # idx 19 -> fold 5
        ]
        rows = []
        for idx, (age, bp, chol, thalach, num) in enumerate(specs):
            bp_tok = str(bp)
            chol_tok = str(chol)
            thalach_tok = str(thalach)
            if include_missing:
                if idx == 1:  # in fold 1 train, fold 2 val
                    chol_tok = "?"
                if idx == 2:  # in fold 1 train, fold 3 val
                    thalach_tok = "?"
                if idx == 0:  # in fold 1 val
                    thalach_tok = ""
            if perturb_fold1_val and idx in (0, 5, 10, 15):
                bp_tok = "9000"
                chol_tok = "9500"
                thalach_tok = "8500"
            rows.append(f"{age},1,2,{bp_tok},{chol_tok},0,1,{thalach_tok},0,1.0,2,0,3,{num}")
        return rows

    def _build_fixture(
        self,
        name="case1",
        *,
        mutate_test=False,
        perturb_fold1_val=False,
        include_missing=False,
    ):
        case_dir = self.root / name
        case_dir.mkdir(parents=True, exist_ok=True)
        train_rows = self._synthetic_train_rows(
            perturb_fold1_val=perturb_fold1_val,
            include_missing=include_missing,
        )
        if mutate_test:
            test_rows = [
                "?,1,4,?,?,1,2,?,1,3.0,3,3,7,0",
                "?,0,4,?,?,1,2,?,1,3.1,3,3,7,0",
                "?,1,4,?,?,1,2,?,1,3.2,3,3,7,0",
                "?,0,4,?,?,1,2,?,1,3.3,3,3,7,0",
                "?,1,4,?,?,1,2,?,1,3.4,3,3,7,0",
            ]
        else:
            test_rows = [
                "99,1,4,999,999,1,2,999,1,3.0,3,3,7,4",
                "98,0,4,998,998,1,2,998,1,3.1,3,3,7,3",
                "97,1,4,997,997,1,2,997,1,3.2,3,3,7,2",
                "96,0,4,996,996,1,2,996,1,3.3,3,3,7,1",
                "95,1,4,995,995,1,2,995,1,3.4,3,3,7,4",
            ]

        data_path = case_dir / "processed.cleveland.data"
        content = "\n".join(train_rows + test_rows) + "\n"
        data_path.write_text(content, encoding="utf-8")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()

        train_ids = [f"cleveland:{i:04d}" for i in range(1, 21)]
        test_ids = [f"cleveland:{i:04d}" for i in range(21, 26)]

        t03_path = case_dir / "t03_metadata.json"
        t04_path = case_dir / "t04_split.json"
        t10_path = case_dir / "t10_lock.json"
        _write_json(t03_path, _t03_manifest(digest))
        _write_json(t04_path, {"cleveland": _five_fold_manifest(digest, train_ids, test_ids)})
        t04_sha = hashlib.sha256(t04_path.read_bytes()).hexdigest()
        _write_json(t10_path, _t10_lock(digest, split_manifest_sha=t04_sha))

        return {
            "dir": case_dir,
            "data_path": data_path,
            "sha256": digest,
            "train_ids": train_ids,
            "test_ids": test_ids,
            "t03_path": t03_path,
            "t04_path": t04_path,
            "t10_path": t10_path,
        }

    def test_schema_separation_oof_rows_fold_splits_and_recomputation(self):
        fx = self._build_fixture("schema_and_oof", include_missing=True)
        run_dir = fx["dir"] / "run_out"
        art_dir = fx["dir"] / "artifacts"

        summary = ab.run_cleveland_ab(
            fx["data_path"],
            output_dir=run_dir,
            artifacts_dir=art_dir,
            metadata_manifest_path=fx["t03_path"],
            split_manifest_path=fx["t04_path"],
            t10_lock_path=fx["t10_path"],
            t06_metrics_path=None,
            require_verified_release=False,
            verify_t06=False,
            trained_at="2026-11-27T00:00:00+00:00",
        )

        # Schema separation: A has 3 features, B extends A with thalach only.
        self.assertEqual(summary["variants"][ab.VARIANT_A]["feature_order"], ["age", "bp", "chol"])
        self.assertEqual(summary["variants"][ab.VARIANT_B]["feature_order"], ["age", "bp", "chol", "thalach"])
        self.assertEqual(summary["n_train"], 20)
        self.assertEqual(summary["n_oof_predictions_per_variant"], 20)
        self.assertEqual(summary["n_oof_predictions_total"], 40)

        # Run directory files exist and metadata stores identical base preprocessor stats.
        for name in ("metadata.json", "metrics.csv", "predictions.csv", "split_manifest.json"):
            self.assertTrue((run_dir / name).is_file(), f"missing {name}")
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["threshold"], 0.5)
        self.assertEqual(metadata["model"], "gaussian_nb")
        self.assertEqual(metadata["seed"], 42)
        self.assertEqual(metadata["prediction_rows"], 40)
        self.assertTrue(metadata["holdout_untouched"])
        for fold_num in range(1, 6):
            split = f"cv_fold_{fold_num}"
            prep_a = metadata["variants"][ab.VARIANT_A]["preprocessor_stats_by_fold"][split]
            prep_b = metadata["variants"][ab.VARIANT_B]["preprocessor_stats_by_fold"][split]
            self.assertEqual(prep_a["feature_order"], ["age", "bp", "chol"])
            self.assertEqual(prep_b["feature_order"], ["age", "bp", "chol", "thalach"])
            self.assertEqual(prep_a["medians"], prep_b["medians"][:3])
            self.assertEqual(prep_a["means"], prep_b["means"][:3])
            self.assertEqual(prep_a["scales"], prep_b["scales"][:3])

        # predictions.csv: exact V1 header, 2*n_train rows, fold recorded in split, paired A/B IDs, 0 test IDs.
        with (run_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(tuple(reader.fieldnames), ab.PREDICTION_FIELDS)
            pred_rows = list(reader)
        self.assertEqual(len(pred_rows), 40)
        valid_splits = {f"cv_fold_{i}" for i in range(1, 6)}
        seen_a, seen_b = {}, {}
        for row in pred_rows:
            self.assertIn(row["split"], valid_splits)
            self.assertNotIn(row["sample_id"], fx["test_ids"])
            self.assertEqual(row["dataset"], "cleveland")
            self.assertEqual(row["experiment"], "ml")
            self.assertEqual(row["covered"], "1")
            score = float(row["score"])
            self.assertEqual(int(row["y_pred"]), int(score >= 0.5))
            if row["variant"] == ab.VARIANT_A:
                seen_a[row["sample_id"]] = (row["split"], int(row["y_true"]))
            else:
                self.assertEqual(row["variant"], ab.VARIANT_B)
                seen_b[row["sample_id"]] = (row["split"], int(row["y_true"]))
        self.assertEqual(set(seen_a), set(fx["train_ids"]))
        self.assertEqual(seen_a, seen_b)

        # Artifacts match run metrics byte-for-byte and folds table matches recomputed predictions.
        self.assertEqual(
            (run_dir / "metrics.csv").read_bytes(),
            (art_dir / "v2_cleveland_ab_metrics.csv").read_bytes(),
        )
        with (art_dir / "v2_cleveland_ab_folds.csv").open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(tuple(reader.fieldnames), ab.FOLD_TABLE_FIELDS)
            fold_rows = list(reader)
        self.assertEqual(len(fold_rows), 5)

        # Independent recomputation from predictions.csv matches folds CSV and summary JSON.
        grouped = {v: {f"cv_fold_{i}": [] for i in range(1, 6)} for v in ab.VARIANTS}
        for row in pred_rows:
            grouped[row["variant"]][row["split"]].append(
                (int(row["y_true"]), int(row["y_pred"]), float(row["score"]))
            )
        recomp_folds = {v: [] for v in ab.VARIANTS}
        for idx, frow in enumerate(fold_rows, 1):
            split = f"cv_fold_{idx}"
            self.assertEqual(frow["fold"], str(idx))
            self.assertEqual(frow["split"], split)
            for v, suffix in ((ab.VARIANT_A, "a"), (ab.VARIANT_B, "b")):
                y_t, y_p, sc = zip(*grouped[v][split])
                m, _ = binary_metrics(y_t, y_p, sc)
                recomp_folds[v].append(m)
                self.assertAlmostEqual(float(frow[f"f1_{suffix}"]), m["f1"], places=12)
                self.assertAlmostEqual(float(frow[f"recall_{suffix}"]), m["recall"], places=12)
                self.assertEqual(int(frow[f"fp_{suffix}"]), m["fp"])
                self.assertEqual(int(frow[f"fn_{suffix}"]), m["fn"])
                self.assertEqual(int(frow[f"tp_{suffix}"]), m["tp"])
                self.assertEqual(int(frow[f"tn_{suffix}"]), m["tn"])
            self.assertAlmostEqual(float(frow["delta_f1"]), float(frow["f1_b"]) - float(frow["f1_a"]), places=12)
            self.assertAlmostEqual(
                float(frow["delta_recall"]), float(frow["recall_b"]) - float(frow["recall_a"]), places=12
            )

        for v in ab.VARIANTS:
            agg = aggregate_metrics(recomp_folds[v])
            self.assertAlmostEqual(summary["summary"][v]["f1_mean"], agg["f1"][0], places=12)
            self.assertAlmostEqual(summary["summary"][v]["f1_std"], agg["f1"][1], places=12)
            self.assertEqual(summary["summary"][v]["pooled"]["fp"], sum(m["fp"] for m in recomp_folds[v]))
            self.assertEqual(summary["summary"][v]["pooled"]["fn"], sum(m["fn"] for m in recomp_folds[v]))

    def test_sha256_and_manifest_checks_reject_every_mismatch(self):
        fx = self._build_fixture("sha_checks")

        # 1. Verified release check fails for synthetic SHA-256 when require_verified_release=True.
        with self.assertRaises(ValueError) as ctx:
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "r_rel",
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=fx["t04_path"],
                t10_lock_path=fx["t10_path"],
                t06_metrics_path=None,
                require_verified_release=True,
                verify_t06=False,
            )
        self.assertIn("verified release", str(ctx.exception))

        # 2. T03 SHA-256 mismatch
        bad_t03 = fx["dir"] / "bad_t03.json"
        _write_json(bad_t03, _t03_manifest("0" * 64))
        with self.assertRaises(ValueError) as ctx:
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "r_t03",
                artifacts_dir=None,
                metadata_manifest_path=bad_t03,
                split_manifest_path=fx["t04_path"],
                t10_lock_path=fx["t10_path"],
                t06_metrics_path=None,
                require_verified_release=False,
                verify_t06=False,
            )
        self.assertIn("T03", str(ctx.exception))

        # 3. T04 SHA-256 mismatch
        bad_t04 = fx["dir"] / "bad_t04.json"
        _write_json(bad_t04, {"cleveland": _five_fold_manifest("1" * 64, fx["train_ids"], fx["test_ids"])})
        bad_t04_sha = hashlib.sha256(bad_t04.read_bytes()).hexdigest()
        t10_for_bad_t04 = fx["dir"] / "t10_for_bad_t04.json"
        _write_json(t10_for_bad_t04, _t10_lock(fx["sha256"], split_manifest_sha=bad_t04_sha))
        with self.assertRaises(ValueError) as ctx:
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "r_t04",
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=bad_t04,
                t10_lock_path=t10_for_bad_t04,
                t06_metrics_path=None,
                require_verified_release=False,
                verify_t06=False,
            )
        self.assertIn("T04", str(ctx.exception))

        # 4. T10 lock source_sha256 mismatch
        bad_t10 = fx["dir"] / "bad_t10.json"
        t04_sha = hashlib.sha256(fx["t04_path"].read_bytes()).hexdigest()
        _write_json(bad_t10, _t10_lock("2" * 64, split_manifest_sha=t04_sha))
        with self.assertRaises(ValueError) as ctx:
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "r_t10",
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=fx["t04_path"],
                t10_lock_path=bad_t10,
                t06_metrics_path=None,
                require_verified_release=False,
                verify_t06=False,
            )
        self.assertIn("T10 lock", str(ctx.exception))

        # 5. T10 lock split manifest digest mismatch
        bad_t10_split_sha = fx["dir"] / "bad_t10_split_sha.json"
        _write_json(bad_t10_split_sha, _t10_lock(fx["sha256"], split_manifest_sha="f" * 64))
        with self.assertRaises(ValueError) as ctx:
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "r_t10_split",
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=fx["t04_path"],
                t10_lock_path=bad_t10_split_sha,
                t06_metrics_path=None,
                require_verified_release=False,
                verify_t06=False,
            )
        self.assertIn("T04 split manifest SHA-256", str(ctx.exception))

        # 6. T10 lock selected model mismatch
        bad_t10_model = fx["dir"] / "bad_t10_model.json"
        _write_json(bad_t10_model, _t10_lock(fx["sha256"], split_manifest_sha=t04_sha, selected_model="knn"))
        with self.assertRaises(ValueError) as ctx:
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "r_t10_model",
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=fx["t04_path"],
                t10_lock_path=bad_t10_model,
                t06_metrics_path=None,
                require_verified_release=False,
                verify_t06=False,
            )
        self.assertIn("selected model", str(ctx.exception))

        # 7. Split manifest feature_order wrong order
        bad_order_t04 = fx["dir"] / "bad_order_t04.json"
        _write_json(
            bad_order_t04,
            {
                "cleveland": _five_fold_manifest(
                    fx["sha256"], fx["train_ids"], fx["test_ids"], feature_order=("bp", "age", "chol")
                )
            },
        )
        bad_order_t10 = fx["dir"] / "bad_order_t10.json"
        _write_json(
            bad_order_t10,
            _t10_lock(fx["sha256"], split_manifest_sha=hashlib.sha256(bad_order_t04.read_bytes()).hexdigest()),
        )
        with self.assertRaises(ValueError) as ctx:
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "r_order",
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=bad_order_t04,
                t10_lock_path=bad_order_t10,
                t06_metrics_path=None,
                require_verified_release=False,
                verify_t06=False,
            )
        self.assertIn("feature_order", str(ctx.exception))

    def test_train_only_isolation_mutating_holdout_produces_identical_results(self):
        fx_a = self._build_fixture("iso_orig", mutate_test=False)
        fx_b = self._build_fixture("iso_mutated", mutate_test=True)
        run_a, art_a = fx_a["dir"] / "run", fx_a["dir"] / "art"
        run_b, art_b = fx_b["dir"] / "run", fx_b["dir"] / "art"

        sum_a = ab.run_cleveland_ab(
            fx_a["data_path"],
            output_dir=run_a,
            artifacts_dir=art_a,
            metadata_manifest_path=fx_a["t03_path"],
            split_manifest_path=fx_a["t04_path"],
            t10_lock_path=fx_a["t10_path"],
            t06_metrics_path=None,
            require_verified_release=False,
            verify_t06=False,
            trained_at="2026-11-27T00:00:00+00:00",
        )
        sum_b = ab.run_cleveland_ab(
            fx_b["data_path"],
            output_dir=run_b,
            artifacts_dir=art_b,
            metadata_manifest_path=fx_b["t03_path"],
            split_manifest_path=fx_b["t04_path"],
            t10_lock_path=fx_b["t10_path"],
            t06_metrics_path=None,
            require_verified_release=False,
            verify_t06=False,
            trained_at="2026-11-27T00:00:00+00:00",
        )

        # Holdout rows differed completely in values and labels, yet all metrics & predictions are bitwise identical!
        self.assertNotEqual(fx_a["sha256"], fx_b["sha256"])
        self.assertEqual((run_a / "metrics.csv").read_bytes(), (run_b / "metrics.csv").read_bytes())
        self.assertEqual((run_a / "predictions.csv").read_bytes(), (run_b / "predictions.csv").read_bytes())
        self.assertEqual(
            (art_a / "v2_cleveland_ab_folds.csv").read_bytes(),
            (art_b / "v2_cleveland_ab_folds.csv").read_bytes(),
        )
        self.assertEqual(sum_a["folds"], sum_b["folds"])
        self.assertEqual(sum_a["summary"], sum_b["summary"])

        meta_a = json.loads((run_a / "metadata.json").read_text(encoding="utf-8"))
        meta_b = json.loads((run_b / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(
            meta_a["variants"][ab.VARIANT_A]["preprocessor_stats_by_fold"],
            meta_b["variants"][ab.VARIANT_A]["preprocessor_stats_by_fold"],
        )
        self.assertEqual(
            meta_a["variants"][ab.VARIANT_B]["preprocessor_stats_by_fold"],
            meta_b["variants"][ab.VARIANT_B]["preprocessor_stats_by_fold"],
        )

    def test_no_preprocessing_leakage_from_validation_fold(self):
        fx_clean = self._build_fixture("leak_clean", perturb_fold1_val=False)
        fx_perturbed = self._build_fixture("leak_perturbed", perturb_fold1_val=True)
        run_clean = fx_clean["dir"] / "run"
        run_perturbed = fx_perturbed["dir"] / "run"

        ab.run_cleveland_ab(
            fx_clean["data_path"],
            output_dir=run_clean,
            artifacts_dir=None,
            metadata_manifest_path=fx_clean["t03_path"],
            split_manifest_path=fx_clean["t04_path"],
            t10_lock_path=fx_clean["t10_path"],
            t06_metrics_path=None,
            require_verified_release=False,
            verify_t06=False,
            trained_at="2026-11-27T00:00:00+00:00",
        )
        ab.run_cleveland_ab(
            fx_perturbed["data_path"],
            output_dir=run_perturbed,
            artifacts_dir=None,
            metadata_manifest_path=fx_perturbed["t03_path"],
            split_manifest_path=fx_perturbed["t04_path"],
            t10_lock_path=fx_perturbed["t10_path"],
            t06_metrics_path=None,
            require_verified_release=False,
            verify_t06=False,
            trained_at="2026-11-27T00:00:00+00:00",
        )

        meta_clean = json.loads((run_clean / "metadata.json").read_text(encoding="utf-8"))
        meta_pert = json.loads((run_perturbed / "metadata.json").read_text(encoding="utf-8"))

        for variant in ab.VARIANTS:
            # Perturbing fold 1's validation rows MUST NOT change fold 1's fitted preprocessor!
            self.assertEqual(
                meta_clean["variants"][variant]["preprocessor_stats_by_fold"]["cv_fold_1"],
                meta_pert["variants"][variant]["preprocessor_stats_by_fold"]["cv_fold_1"],
            )
            # Those same rows ARE in fold 2's training split, so fold 2's fitted preprocessor MUST change!
            self.assertNotEqual(
                meta_clean["variants"][variant]["preprocessor_stats_by_fold"]["cv_fold_2"]["means"],
                meta_pert["variants"][variant]["preprocessor_stats_by_fold"]["cv_fold_2"]["means"],
            )

    def test_t06_baseline_verification_gate_passes_and_detects_mismatches(self):
        fx = self._build_fixture("t06_gate")
        base_summary = ab.run_cleveland_ab(
            fx["data_path"],
            output_dir=fx["dir"] / "run_init",
            artifacts_dir=None,
            metadata_manifest_path=fx["t03_path"],
            split_manifest_path=fx["t04_path"],
            t10_lock_path=fx["t10_path"],
            t06_metrics_path=None,
            require_verified_release=False,
            verify_t06=False,
        )

        t06_ok = fx["dir"] / "t06_ok.csv"
        _build_t06_metrics_from_summary(t06_ok, base_summary)

        gated_summary = ab.run_cleveland_ab(
            fx["data_path"],
            output_dir=fx["dir"] / "run_gated",
            artifacts_dir=None,
            metadata_manifest_path=fx["t03_path"],
            split_manifest_path=fx["t04_path"],
            t10_lock_path=fx["t10_path"],
            t06_metrics_path=t06_ok,
            require_verified_release=False,
            verify_t06=True,
        )
        self.assertTrue(gated_summary["t06_baseline_verification"]["passed"])
        self.assertEqual(gated_summary["t06_baseline_verification"]["max_abs_diff"], 0.0)

        # Perturb fold 3 F1 by 1e-8 (> 1e-12 tolerance) -> gate MUST reject!
        t06_bad_fold = fx["dir"] / "t06_bad_fold.csv"
        lines = t06_ok.read_text(encoding="utf-8").splitlines()
        mutated_lines = []
        for line in lines:
            if ",cv_fold_3,all," in line:
                parts = line.split(",")
                parts[7] = repr(float(parts[7]) + 1e-8)
                line = ",".join(parts)
            mutated_lines.append(line)
        t06_bad_fold.write_text("\n".join(mutated_lines) + "\n", encoding="utf-8")

        with self.assertRaises(ValueError) as ctx:
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "run_bad_fold",
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=fx["t04_path"],
                t10_lock_path=fx["t10_path"],
                t06_metrics_path=t06_bad_fold,
                require_verified_release=False,
                verify_t06=True,
            )
        self.assertIn("cv_fold_3", str(ctx.exception))
        self.assertFalse((fx["dir"] / "run_bad_fold").exists())

        # Perturb aggregate cv mean F1 -> gate MUST reject!
        t06_bad_mean = fx["dir"] / "t06_bad_mean.csv"
        mutated_mean = []
        for line in lines:
            if ",cv,all," in line:
                parts = line.split(",")
                parts[7] = repr(float(parts[7]) + 1e-8)
                line = ",".join(parts)
            mutated_mean.append(line)
        t06_bad_mean.write_text("\n".join(mutated_mean) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "run_bad_mean",
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=fx["t04_path"],
                t10_lock_path=fx["t10_path"],
                t06_metrics_path=t06_bad_mean,
                require_verified_release=False,
                verify_t06=True,
            )
        self.assertIn("cv mean", str(ctx.exception))

        # Missing fold row in T06 CSV -> gate MUST reject!
        t06_missing = fx["dir"] / "t06_missing.csv"
        t06_missing.write_text(
            "\n".join(line for line in lines if ",cv_fold_5," not in line) + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(ValueError) as ctx:
            ab.load_t06_cleveland_baseline(t06_missing)
        self.assertIn("cv_fold_5", str(ctx.exception))

    def test_verify_predictions_against_metrics_catches_tampering(self):
        fx = self._build_fixture("tamper")
        run_dir = fx["dir"] / "run"
        ab.run_cleveland_ab(
            fx["data_path"],
            output_dir=run_dir,
            artifacts_dir=None,
            metadata_manifest_path=fx["t03_path"],
            split_manifest_path=fx["t04_path"],
            t10_lock_path=fx["t10_path"],
            t06_metrics_path=None,
            require_verified_release=False,
            verify_t06=False,
        )
        split_entry = json.loads(fx["t04_path"].read_text(encoding="utf-8"))["cleveland"]
        pred_path = run_dir / "predictions.csv"
        met_path = run_dir / "metrics.csv"

        # Clean run verifies with 0 diff
        check = ab.verify_predictions_against_metrics(pred_path, met_path, split_entry)
        self.assertTrue(check["passed"])
        self.assertEqual(check["total_rows"], 40)
        self.assertEqual(check["max_abs_diff"], 0.0)

        # Case 1: drop a prediction row -> row count mismatch
        pred_lines = pred_path.read_text(encoding="utf-8").splitlines()
        short_pred = fx["dir"] / "short_predictions.csv"
        short_pred.write_text("\n".join(pred_lines[:-1]) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ab.verify_predictions_against_metrics(short_pred, met_path, split_entry)

        # Case 2: wrong split label ("validation" instead of "cv_fold_1")
        bad_split_pred = fx["dir"] / "bad_split.csv"
        bad_split_pred.write_text(
            pred_path.read_text(encoding="utf-8").replace(",cv_fold_1,", ",validation,", 1),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            ab.verify_predictions_against_metrics(bad_split_pred, met_path, split_entry)

        # Case 3: holdout test_id injected
        leaked_pred = fx["dir"] / "leaked_pred.csv"
        leaked_pred.write_text(
            pred_path.read_text(encoding="utf-8").replace("cleveland:0001", "cleveland:0021", 1),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError) as ctx:
            ab.verify_predictions_against_metrics(leaked_pred, met_path, split_entry)
        self.assertIn("holdout", str(ctx.exception))

        # Case 4: metric value tampered in metrics.csv
        met_lines = met_path.read_text(encoding="utf-8").splitlines()
        tampered_met = fx["dir"] / "tampered_metrics.csv"
        new_met = []
        for line in met_lines:
            if ",cleveland_a_3f,cv_fold_1,all,4,f1," in line:
                parts = line.split(",")
                parts[7] = repr(float(parts[7]) + 0.05)
                line = ",".join(parts)
            new_met.append(line)
        tampered_met.write_text("\n".join(new_met) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            ab.verify_predictions_against_metrics(pred_path, tampered_met, split_entry)
        self.assertIn("value mismatch", str(ctx.exception))

    def test_overwrite_protection_force_determinism_and_cli(self):
        fx = self._build_fixture("det_and_cli")
        run_1 = fx["dir"] / "results" / "syn-run-1"
        run_2 = fx["dir"] / "results" / "syn-run-2"
        art_1 = fx["dir"] / "art_1"
        art_2 = fx["dir"] / "art_2"
        fixed_ts = "2026-11-27T00:00:00+00:00"

        ab.run_cleveland_ab(
            fx["data_path"],
            output_dir=run_1,
            artifacts_dir=art_1,
            metadata_manifest_path=fx["t03_path"],
            split_manifest_path=fx["t04_path"],
            t10_lock_path=fx["t10_path"],
            t06_metrics_path=None,
            require_verified_release=False,
            verify_t06=False,
            trained_at=fixed_ts,
        )

        # Refuse overwrite without force=True
        with self.assertRaises(FileExistsError):
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=run_1,
                artifacts_dir=art_1,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=fx["t04_path"],
                t10_lock_path=fx["t10_path"],
                t06_metrics_path=None,
                require_verified_release=False,
                verify_t06=False,
                force=False,
                trained_at=fixed_ts,
            )

        # Second run with --force replaces cleanly; separate run_2 matches run_1 byte-for-byte on CSVs & split manifest.
        ab.run_cleveland_ab(
            fx["data_path"],
            output_dir=run_1,
            artifacts_dir=art_1,
            metadata_manifest_path=fx["t03_path"],
            split_manifest_path=fx["t04_path"],
            t10_lock_path=fx["t10_path"],
            t06_metrics_path=None,
            require_verified_release=False,
            verify_t06=False,
            force=True,
            trained_at=fixed_ts,
        )
        ab.run_cleveland_ab(
            fx["data_path"],
            output_dir=run_2,
            artifacts_dir=art_2,
            metadata_manifest_path=fx["t03_path"],
            split_manifest_path=fx["t04_path"],
            t10_lock_path=fx["t10_path"],
            t06_metrics_path=None,
            require_verified_release=False,
            verify_t06=False,
            trained_at=fixed_ts,
        )
        for name in ("metrics.csv", "predictions.csv", "split_manifest.json"):
            self.assertEqual((run_1 / name).read_bytes(), (run_2 / name).read_bytes())
        for name in ("v2_cleveland_ab_folds.csv", "v2_cleveland_ab_metrics.csv"):
            self.assertEqual((art_1 / name).read_bytes(), (art_2 / name).read_bytes())

        # CLI guards reject unsafe --run-id and missing --cleveland.
        for bad_argv in (
            ["--run-id", "../escape", "--cleveland", str(fx["data_path"])],
            ["--run-id", "sub/dir", "--cleveland", str(fx["data_path"])],
            ["--run-id", "ok-run"],
        ):
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as ctx:
                    ab.main(bad_argv)
            self.assertEqual(ctx.exception.code, 2)

        # CLI end-to-end with patched verified SHA-256 and matching synthetic T06 CSV.
        t06_ok = fx["dir"] / "t06_cli.csv"
        _build_t06_metrics_from_summary(
            t06_ok, json.loads((art_1 / "v2_cleveland_ab_summary.json").read_text(encoding="utf-8"))
        )
        cli_results = fx["dir"] / "cli_results"
        cli_art = fx["dir"] / "cli_art"
        stdout = io.StringIO()
        with patch.dict(
            "medical_expert.data.loaders.SOURCES",
            {"cleveland": {**ab.load_cleveland(fx["data_path"])[1]["source"], "verified_sha256": fx["sha256"]}},
        ):
            with redirect_stdout(stdout):
                ab.main(
                    [
                        "--cleveland",
                        str(fx["data_path"]),
                        "--run-id",
                        "cli-ab-test",
                        "--results-dir",
                        str(cli_results),
                        "--artifacts-dir",
                        str(cli_art),
                        "--metadata-manifest",
                        str(fx["t03_path"]),
                        "--split-manifest",
                        str(fx["t04_path"]),
                        "--t10-lock",
                        str(fx["t10_path"]),
                        "--t06-metrics",
                        str(t06_ok),
                        "--trained-at",
                        fixed_ts,
                    ]
                )
        self.assertIn("T06 Variant A gate PASSED", stdout.getvalue())
        self.assertTrue((cli_results / "cli-ab-test" / "predictions.csv").is_file())
        self.assertTrue((cli_art / "v2_cleveland_ab_summary.json").is_file())

    def test_conclusion_builder_handles_mixed_degradation_and_tie_regimes(self):
        base_a = {
            "f1_mean": 0.60,
            "f1_std": 0.02,
            "recall_mean": 0.55,
            "pooled": {"tp": 55, "fp": 30, "fn": 45, "tn": 70},
        }
        base_b = {
            "f1_mean": 0.58,
            "f1_std": 0.05,
            "recall_mean": 0.52,
            "pooled": {"tp": 52, "fp": 32, "fn": 48, "tn": 68},
        }
        comp_deg = {
            "mean_delta_f1": -0.02,
            "min_delta_f1": -0.05,
            "max_delta_f1": 0.01,
            "fold_outcomes": {"b_wins": 1, "b_losses": 4, "ties": 0},
        }
        res_deg = ab._build_conclusion(base_a, base_b, comp_deg, 200)
        self.assertEqual(res_deg["direction"], "mixed_degradation")
        self.assertIn("1 win, 4 losses, 0 ties", res_deg["summary_en"])
        self.assertIn("nghiệm pháp gắng sức", res_deg["availability_constraint"])
        self.assertEqual(res_deg["deployment_recommendation"], "do_not_deploy_without_independent_evaluation")

        comp_tie = {
            "mean_delta_f1": 0.0,
            "min_delta_f1": 0.0,
            "max_delta_f1": 0.0,
            "fold_outcomes": {"b_wins": 0, "b_losses": 0, "ties": 5},
        }
        res_tie = ab._build_conclusion(base_a, base_a, comp_tie, 200)
        self.assertEqual(res_tie["direction"], "no_change")
        self.assertIn("0 wins, 0 losses, 5 ties", res_tie["summary_en"])

        # Mixed improvement with std decrease vs increase vs equal uses accurate Vietnamese phrasing.
        comp_mix = {
            "mean_delta_f1": 0.03,
            "min_delta_f1": -0.02,
            "max_delta_f1": 0.07,
            "fold_outcomes": {"b_wins": 4, "b_losses": 1, "ties": 0},
        }
        high_std = {**base_a, "f1_std": 0.08}
        low_std = {**base_b, "f1_mean": 0.63, "f1_std": 0.03}
        res_dec = ab._build_conclusion(high_std, low_std, comp_mix, 200)
        self.assertEqual(res_dec["direction"], "mixed_improvement")
        self.assertIn("giảm từ 0.0800 xuống 0.0300", res_dec["summary_vi"])
        res_inc = ab._build_conclusion(base_a, {**base_b, "f1_mean": 0.63, "f1_std": 0.05}, comp_mix, 200)
        self.assertIn("tăng từ 0.0200 lên 0.0500", res_inc["summary_vi"])
        res_eq = ab._build_conclusion(base_a, {**base_b, "f1_mean": 0.63, "f1_std": 0.02}, comp_mix, 200)
        self.assertIn("giữ nguyên ở 0.0200", res_eq["summary_vi"])

    def test_verification_rejects_nan_malformed_csv_out_of_range_scores_and_folds_tampering(self):
        fx = self._build_fixture("strict_verify")
        run_dir = fx["dir"] / "run"
        art_dir = fx["dir"] / "art"
        summary = ab.run_cleveland_ab(
            fx["data_path"],
            output_dir=run_dir,
            artifacts_dir=art_dir,
            metadata_manifest_path=fx["t03_path"],
            split_manifest_path=fx["t04_path"],
            t10_lock_path=fx["t10_path"],
            t06_metrics_path=None,
            require_verified_release=False,
            verify_t06=False,
        )
        self.assertTrue(summary["predictions_recomputation_verification"]["folds_csv_match"])
        split_entry = json.loads(fx["t04_path"].read_text(encoding="utf-8"))["cleveland"]
        pred_path = run_dir / "predictions.csv"
        met_path = run_dir / "metrics.csv"
        folds_path = art_dir / "v2_cleveland_ab_folds.csv"

        # 1. NaN in metrics.csv value or std must raise ValueError (not silently pass).
        met_lines = met_path.read_text(encoding="utf-8").splitlines()
        for col_idx, marker in ((7, ",cleveland_a_3f,cv_fold_1,all,4,f1,"), (8, ",cleveland_a_3f,cv,all,20,f1,")):
            nan_met = fx["dir"] / f"nan_met_{col_idx}.csv"
            mutated = []
            for line in met_lines:
                if marker in line:
                    parts = line.split(",")
                    parts[col_idx] = "nan"
                    line = ",".join(parts)
                mutated.append(line)
            nan_met.write_text("\n".join(mutated) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ab.verify_predictions_against_metrics(pred_path, nan_met, split_entry)

        # 2. Extra or missing CSV columns in predictions.csv / metrics.csv raise ValueError (never TypeError).
        pred_lines = pred_path.read_text(encoding="utf-8").splitlines()
        pred_extra = fx["dir"] / "pred_extra.csv"
        pred_extra.write_text("\n".join([pred_lines[0], pred_lines[1] + ",EXTRA", *pred_lines[2:]]) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ab.verify_predictions_against_metrics(pred_extra, met_path, split_entry)

        pred_short = fx["dir"] / "pred_short.csv"
        short_row = ",".join(pred_lines[1].split(",")[:-1])
        pred_short.write_text("\n".join([pred_lines[0], short_row, *pred_lines[2:]]) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ab.verify_predictions_against_metrics(pred_short, met_path, split_entry)

        met_extra = fx["dir"] / "met_extra.csv"
        met_extra.write_text("\n".join([met_lines[0], met_lines[1] + ",EXTRA", *met_lines[2:]]) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ab.verify_predictions_against_metrics(pred_path, met_extra, split_entry)

        # 3. Out-of-range probability score (> 1.0) raises ValueError.
        pred_oob = fx["dir"] / "pred_oob.csv"
        oob_lines = list(pred_lines)
        for idx in range(1, len(oob_lines)):
            parts = oob_lines[idx].split(",")
            if parts[6] == "1":
                parts[7] = "2.5"
                oob_lines[idx] = ",".join(parts)
                break
        pred_oob.write_text("\n".join(oob_lines) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ab.verify_predictions_against_metrics(pred_oob, met_path, split_entry)

        # 4. Tampered folds CSV (changed delta_f1 or NaN) raises ValueError when folds_path is checked.
        fold_lines = folds_path.read_text(encoding="utf-8").splitlines()
        bad_folds = fx["dir"] / "bad_folds.csv"
        parts = fold_lines[1].split(",")
        parts[5] = "nan"
        bad_folds.write_text("\n".join([fold_lines[0], ",".join(parts), *fold_lines[2:]]) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ab.verify_predictions_against_metrics(pred_path, met_path, split_entry, folds_path=bad_folds)

        # 5. T06 CSV with extra column or mismatched n raises ValueError.
        t06_base = fx["dir"] / "t06_base.csv"
        _build_t06_metrics_from_summary(t06_base, summary)
        t06_lines = t06_base.read_text(encoding="utf-8").splitlines()
        t06_extra = fx["dir"] / "t06_extra.csv"
        t06_extra.write_text("\n".join([t06_lines[0], t06_lines[1] + ",EXTRA", *t06_lines[2:]]) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ab.load_t06_cleveland_baseline(t06_extra)

        t06_bad_n = fx["dir"] / "t06_bad_n.csv"
        n_parts = t06_lines[1].split(",")
        n_parts[5] = "999"
        t06_bad_n.write_text("\n".join([t06_lines[0], ",".join(n_parts), *t06_lines[2:]]) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "run_bad_t06_n",
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=fx["t04_path"],
                t10_lock_path=fx["t10_path"],
                t06_metrics_path=t06_bad_n,
                require_verified_release=False,
                verify_t06=True,
            )
        self.assertIn("actual n=", str(ctx.exception))

    def test_strict_manifest_types_non_dir_output_single_class_and_cli_flags(self):
        fx = self._build_fixture("edge_guards")
        t04_sha = hashlib.sha256(fx["t04_path"].read_bytes()).hexdigest()

        # 1. Float seed in T10 lock or T04 split rejected.
        t10_float = fx["dir"] / "t10_float.json"
        _write_json(t10_float, _t10_lock(fx["sha256"], split_manifest_sha=t04_sha, seed=42.0))
        with self.assertRaises(ValueError):
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "r_flt",
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=fx["t04_path"],
                t10_lock_path=t10_float,
                t06_metrics_path=None,
                require_verified_release=False,
                verify_t06=False,
            )

        # 2. T10 lock missing method_sha256 fails closed.
        t10_no_method = fx["dir"] / "t10_no_method.json"
        _write_json(t10_no_method, _t10_lock(fx["sha256"], split_manifest_sha=None))
        with self.assertRaises(ValueError) as ctx:
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "r_nomethod",
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=fx["t04_path"],
                t10_lock_path=t10_no_method,
                t06_metrics_path=None,
                require_verified_release=False,
                verify_t06=False,
            )
        self.assertIn("method_sha256", str(ctx.exception))

        # 3. Non-list / dict feature_order in T04 raises ValueError (not TypeError or silent accept).
        for bad_fo in (123, None, {"age": 1, "bp": 2, "chol": 3}):
            m = _five_fold_manifest(fx["sha256"], fx["train_ids"], fx["test_ids"])
            m["feature_order"] = bad_fo
            t04_bad = fx["dir"] / f"t04_fo_{type(bad_fo).__name__}.json"
            _write_json(t04_bad, {"cleveland": m})
            t10_bad = fx["dir"] / f"t10_fo_{type(bad_fo).__name__}.json"
            _write_json(
                t10_bad,
                _t10_lock(fx["sha256"], split_manifest_sha=hashlib.sha256(t04_bad.read_bytes()).hexdigest()),
            )
            with self.assertRaises(ValueError):
                ab.run_cleveland_ab(
                    fx["data_path"],
                    output_dir=fx["dir"] / f"r_fo_{type(bad_fo).__name__}",
                    artifacts_dir=None,
                    metadata_manifest_path=fx["t03_path"],
                    split_manifest_path=t04_bad,
                    t10_lock_path=t10_bad,
                    t06_metrics_path=None,
                    require_verified_release=False,
                    verify_t06=False,
                )

        # 4. Existing regular file at output_dir or artifacts_dir with force=True raises ValueError and stays intact.
        existing_file = fx["dir"] / "precious.txt"
        existing_file.write_text("keep-me", encoding="utf-8")
        with self.assertRaises(ValueError):
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=existing_file,
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=fx["t04_path"],
                t10_lock_path=fx["t10_path"],
                t06_metrics_path=None,
                require_verified_release=False,
                verify_t06=False,
                force=True,
            )
        self.assertTrue(existing_file.is_file())
        self.assertEqual(existing_file.read_text(encoding="utf-8"), "keep-me")
        self.assertEqual(list(fx["dir"].glob(".backup-*")), [])

        # 5. verify_t06=False with default t06_metrics_path omits t06_metrics from manifests; verify_t06=True + None raises ValueError.
        s_unverified = ab.run_cleveland_ab(
            fx["data_path"],
            output_dir=fx["dir"] / "r_unver",
            artifacts_dir=None,
            metadata_manifest_path=fx["t03_path"],
            split_manifest_path=fx["t04_path"],
            t10_lock_path=fx["t10_path"],
            require_verified_release=False,
            verify_t06=False,
        )
        self.assertNotIn("t06_metrics", s_unverified["manifests"])
        self.assertIsNone(s_unverified["t06_baseline_verification"])
        with self.assertRaises(ValueError):
            ab.run_cleveland_ab(
                fx["data_path"],
                output_dir=fx["dir"] / "r_need_t06",
                artifacts_dir=None,
                metadata_manifest_path=fx["t03_path"],
                split_manifest_path=fx["t04_path"],
                t10_lock_path=fx["t10_path"],
                t06_metrics_path=None,
                require_verified_release=False,
                verify_t06=True,
            )

        # 6. Single-class training fold raises clear ValueError instead of IndexError.
        one_cls_dir = fx["dir"] / "one_cls"
        one_cls_dir.mkdir()
        one_cls_rows = [f"{40+i},1,2,{120+i},{200+i},0,1,{150+i},0,1.0,2,0,3,0" for i in range(20)]
        one_cls_test = [f"{70+i},1,4,{140+i},{250+i},1,2,{130+i},1,3.0,3,3,7,1" for i in range(5)]
        oc_data = one_cls_dir / "processed.cleveland.data"
        oc_content = "\n".join(one_cls_rows + one_cls_test) + "\n"
        oc_data.write_text(oc_content, encoding="utf-8")
        oc_sha = hashlib.sha256(oc_content.encode("utf-8")).hexdigest()
        oc_t03, oc_t04, oc_t10 = one_cls_dir / "t03.json", one_cls_dir / "t04.json", one_cls_dir / "t10.json"
        _write_json(oc_t03, _t03_manifest(oc_sha))
        _write_json(oc_t04, {"cleveland": _five_fold_manifest(oc_sha, fx["train_ids"], fx["test_ids"])})
        _write_json(oc_t10, _t10_lock(oc_sha, split_manifest_sha=hashlib.sha256(oc_t04.read_bytes()).hexdigest()))
        with self.assertRaises(ValueError) as ctx:
            ab.run_cleveland_ab(
                oc_data,
                output_dir=one_cls_dir / "run",
                artifacts_dir=None,
                metadata_manifest_path=oc_t03,
                split_manifest_path=oc_t04,
                t10_lock_path=oc_t10,
                t06_metrics_path=None,
                require_verified_release=False,
                verify_t06=False,
            )
        self.assertIn("both binary classes", str(ctx.exception))

        # 7. CLI --data-dir, --no-artifacts, --force, empty --trained-at, and --seed mismatch.
        t06_ok = fx["dir"] / "t06_datadir.csv"
        _build_t06_metrics_from_summary(t06_ok, s_unverified)
        cli_res = fx["dir"] / "cli_dd_res"
        cli_art_skip = fx["dir"] / "cli_dd_art_skip"
        with patch.dict(
            "medical_expert.data.loaders.SOURCES",
            {"cleveland": {**ab.load_cleveland(fx["data_path"])[1]["source"], "verified_sha256": fx["sha256"]}},
        ):
            out = io.StringIO()
            with redirect_stdout(out):
                ab.main(
                    [
                        "--data-dir",
                        str(fx["dir"]),
                        "--run-id",
                        "dd-run",
                        "--results-dir",
                        str(cli_res),
                        "--artifacts-dir",
                        str(cli_art_skip),
                        "--no-artifacts",
                        "--metadata-manifest",
                        str(fx["t03_path"]),
                        "--split-manifest",
                        str(fx["t04_path"]),
                        "--t10-lock",
                        str(fx["t10_path"]),
                        "--t06-metrics",
                        str(t06_ok),
                    ]
                )
            self.assertTrue((cli_res / "dd-run" / "predictions.csv").is_file())
            self.assertFalse(cli_art_skip.exists())

            # Re-running with --force overwrites cleanly; --seed 43 and empty --trained-at exit with code 2.
            out2 = io.StringIO()
            with redirect_stdout(out2):
                ab.main(
                    [
                        "--data-dir",
                        str(fx["dir"]),
                        "--run-id",
                        "dd-run",
                        "--results-dir",
                        str(cli_res),
                        "--no-artifacts",
                        "--force",
                        "--metadata-manifest",
                        str(fx["t03_path"]),
                        "--split-manifest",
                        str(fx["t04_path"]),
                        "--t10-lock",
                        str(fx["t10_path"]),
                        "--t06-metrics",
                        str(t06_ok),
                    ]
                )
            for extra_flags in (["--seed", "43"], ["--trained-at", "  "]):
                err = io.StringIO()
                with redirect_stderr(err):
                    with self.assertRaises(SystemExit) as ctx:
                        ab.main(
                            [
                                "--data-dir",
                                str(fx["dir"]),
                                "--run-id",
                                "dd-run-err",
                                "--results-dir",
                                str(cli_res),
                                "--no-artifacts",
                                "--metadata-manifest",
                                str(fx["t03_path"]),
                                "--split-manifest",
                                str(fx["t04_path"]),
                                "--t10-lock",
                                str(fx["t10_path"]),
                                "--t06-metrics",
                                str(t06_ok),
                                *extra_flags,
                            ]
                        )
                self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
