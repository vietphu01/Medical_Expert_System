"""Unit tests for V2-01 train-only data verification and summary using synthetic fixtures only."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from medical_expert.data import loaders
from medical_expert.data.loaders import load_cleveland, load_cleveland_v2, load_pima
from medical_expert.data.pipeline import make_manifest
from scripts.v2_train_summary import (
    generate_train_summary,
    main as summary_main,
    summarize_dataset,
)


PIMA_HEADER = """% Synthetic fixture matching OpenML diabetes #37 ARFF schema
@relation pima_diabetes
@attribute 'preg' real
@attribute 'plas' real
@attribute 'pres' real
@attribute 'skin' real
@attribute 'insu' real
@attribute 'mass' real
@attribute 'pedi' real
@attribute 'age' real
@attribute 'class' { tested_negative, tested_positive}
@data
"""


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _five_fold_manifest(dataset, feature_order, sha256_hex, train_ids, test_ids, *, seed=42):
    folds = []
    buckets = [[] for _ in range(5)]
    for idx, sample_id in enumerate(train_ids):
        buckets[idx % 5].append(sample_id)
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
        "dataset": dataset,
        "source_sha256": sha256_hex,
        "feature_order": list(feature_order),
        "seed": seed,
        "train_ids": list(train_ids),
        "test_ids": list(test_ids),
        "folds": folds,
    }


def _t03_entry(dataset, sha256_hex):
    return {
        "dataset": dataset,
        "source": {
            "sha256": sha256_hex,
            "verified_sha256": sha256_hex,
            "matches_verified_release": True,
        },
    }


class V2DataSummaryTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)

    def _build_synthetic_cleveland(self, *, mutate_test=False):
        # 10 train rows (ids 0001..0010): 6 negative (0), 4 positive (1..4)
        # Missing on train: 1 missing chol (0002), 2 missing thalach (0003 '?', 0008 ''), 0 missing age/bp
        train_rows = [
            "45,1,2,120,200,0,1,150,0,1.0,2,0,3,0",
            "52,0,3,130,?,0,0,162,0,0.4,1,0,3,0",
            "60,1,4,140,240,1,2,?,1,2.0,2,1,7,1",
            "48,1,1,118,210,0,0,170,0,0.0,1,0,3,0",
            "63,1,4,145,260,0,2,132,1,2.3,3,2,7,2",
            "54,0,2,125,220,0,0,158,0,0.8,1,0,3,0",
            "67,1,4,152,275,1,2,125,1,1.8,2,2,7,3",
            "50,0,3,128,215,0,0,,0,0.2,1,0,3,0",
            "58,1,4,136,245,0,2,140,1,1.5,2,1,6,4",
            "41,0,2,115,195,0,0,175,0,0.0,1,0,3,0",
        ]
        # 4 test rows (ids 0011..0014): deliberately packed with missing values and positive labels
        if mutate_test:
            test_rows = [
                "70,1,4,160,300,1,2,110,1,3.0,3,3,7,0",
                "71,0,4,165,305,1,2,112,1,3.1,3,3,7,0",
                "72,1,4,170,310,1,2,114,1,3.2,3,3,7,0",
                "73,0,4,175,315,1,2,116,1,3.3,3,3,7,0",
            ]
        else:
            test_rows = [
                "?,1,4,?,?,1,2,?,1,3.0,3,3,7,1",
                "?,0,4,?,?,1,2,?,1,3.1,3,3,7,2",
                "?,1,4,?,?,1,2,?,1,3.2,3,3,7,3",
                "?,0,4,?,?,1,2,?,1,3.3,3,3,7,4",
            ]
        path = self.root / "processed.cleveland.data"
        content = "\n".join(train_rows + test_rows) + "\n"
        path.write_text(content, encoding="utf-8")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        train_ids = [f"cleveland:{i:04d}" for i in range(1, 11)]
        test_ids = [f"cleveland:{i:04d}" for i in range(11, 15)]
        return path, digest, train_ids, test_ids

    def _build_synthetic_pima(self, *, mutate_test=False):
        # 10 train rows (ids 0001..0010): 7 negative, 3 positive
        # glucose (plas): 2 zero-sentinels (0001, 0006) + 1 native '?' (0003) => 3 missing
        # bmi (mass): 1 zero-sentinel (0002) + 1 native '' (0008) => 2 missing
        # age: 0 missing (note 0010 has preg=0 which is valid and unselected)
        train_rows = [
            "1,0,70,20,80,25.5,0.4,30,tested_negative",
            "2,110,72,22,85,0,0.5,32,tested_negative",
            "3,?,74,24,90,28.0,0.6,35,tested_positive",
            "4,140,76,26,95,31.2,0.7,40,tested_positive",
            "5,95,68,18,75,23.1,0.3,25,tested_negative",
            "6,0,70,21,82,27.4,0.45,38,tested_negative",
            "7,155,80,30,110,34.5,0.8,45,tested_positive",
            "8,105,66,19,70,,0.35,28,tested_negative",
            "9,120,74,25,88,29.0,0.55,33,tested_negative",
            "0,90,64,17,65,22.0,0.25,22,tested_negative",
        ]
        # 4 test rows (ids 0011..0014): deliberately packed with 0-sentinels, '?' and positive labels
        if mutate_test:
            test_rows = [
                "1,130,70,20,80,26.0,0.4,41,tested_negative",
                "2,132,72,20,80,27.0,0.4,42,tested_negative",
                "3,134,74,20,80,28.0,0.4,43,tested_negative",
                "4,136,76,20,80,29.0,0.4,44,tested_negative",
            ]
        else:
            test_rows = [
                "1,0,70,20,80,0,0.4,?,tested_positive",
                "2,?,72,20,80,0,0.4,?,tested_positive",
                "3,0,74,20,80,?,0.4,?,tested_positive",
                "4,0,76,20,80,0,0.4,?,tested_positive",
            ]
        path = self.root / "diabetes.arff"
        content = PIMA_HEADER + "\n".join(train_rows + test_rows) + "\n"
        path.write_text(content, encoding="utf-8")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        train_ids = [f"pima:{i:04d}" for i in range(1, 11)]
        test_ids = [f"pima:{i:04d}" for i in range(11, 15)]
        return path, digest, train_ids, test_ids

    def _write_manifests(self, clev_digest, clev_train, clev_test, pima_digest, pima_train, pima_test):
        t03_path = self.root / "t03_metadata.json"
        t04_path = self.root / "t04_split.json"
        _write_json(
            t03_path,
            {
                "cleveland": _t03_entry("cleveland", clev_digest),
                "pima": _t03_entry("pima", pima_digest),
            },
        )
        _write_json(
            t04_path,
            {
                "cleveland": _five_fold_manifest(
                    "cleveland", ["age", "bp", "chol"], clev_digest, clev_train, clev_test
                ),
                "pima": _five_fold_manifest(
                    "pima", ["glucose", "bmi", "age"], pima_digest, pima_train, pima_test
                ),
            },
        )
        return t03_path, t04_path

    def test_load_cleveland_v2_preserves_v1_ids_and_extracts_thalach(self):
        clev_path, _, _, _ = self._build_synthetic_cleveland()
        v1_samples, v1_meta = load_cleveland(clev_path)
        v2_samples, v2_meta = load_cleveland_v2(clev_path)

        self.assertEqual(v1_meta["feature_order"], ["age", "bp", "chol"])
        self.assertEqual(v2_meta["feature_order"], ["age", "bp", "chol", "thalach"])
        self.assertEqual([s.sample_id for s in v1_samples], [s.sample_id for s in v2_samples])
        self.assertEqual([s.y for s in v1_samples], [s.y for s in v2_samples])
        self.assertEqual(v1_meta["source"]["sha256"], v2_meta["source"]["sha256"])
        self.assertEqual(v2_samples[0].features, {"age": 45, "bp": 120.0, "chol": 200.0, "thalach": 150.0})
        self.assertIsNone(v2_samples[2].features["thalach"])
        self.assertIsNone(v2_samples[7].features["thalach"])

        # Reject non-numeric thalach value
        bad_path = self.root / "bad_cleveland.data"
        bad_path.write_text("45,1,2,120,200,0,1,not_a_num,0,1.0,2,0,3,0\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            load_cleveland_v2(bad_path)
        self.assertIn("thalach", str(ctx.exception))

    def test_train_only_counts_missing_and_test_isolation(self):
        clev_path, clev_sha, clev_train, clev_test = self._build_synthetic_cleveland()
        pima_path, pima_sha, pima_train, pima_test = self._build_synthetic_pima()
        t03_path, t04_path = self._write_manifests(
            clev_sha, clev_train, clev_test, pima_sha, pima_train, pima_test
        )

        out_dir = self.root / "artifacts"
        payload = generate_train_summary(
            {"cleveland": clev_path, "pima": pima_path},
            out_dir=out_dir,
            metadata_manifest_path=t03_path,
            split_manifest_path=t04_path,
            require_verified_release=False,
        )

        self.assertEqual(payload["pending_datasets"], [])
        clev = payload["datasets"]["cleveland"]
        self.assertEqual(clev["n_source_rows"], 14)
        self.assertEqual(clev["n_source_cols"], 14)
        self.assertEqual(clev["n_features"], 4)
        self.assertEqual(clev["n_train"], 10)
        self.assertEqual(clev["denominator"], 10)
        self.assertEqual(clev["label_counts"], {"0": 6, "1": 4})
        self.assertEqual(clev["missing_before_imputation"]["age"]["n_missing"], 0)
        self.assertEqual(clev["missing_before_imputation"]["bp"]["n_missing"], 0)
        self.assertEqual(clev["missing_before_imputation"]["chol"]["n_missing"], 1)
        self.assertEqual(clev["missing_before_imputation"]["thalach"]["n_missing"], 2)
        self.assertEqual(clev["missing_before_imputation"]["thalach"]["n_non_missing"], 8)
        self.assertEqual(clev["missing_before_imputation"]["thalach"]["n_train"], 10)

        pima = payload["datasets"]["pima"]
        self.assertEqual(pima["n_source_rows"], 14)
        self.assertEqual(pima["n_source_cols"], 9)
        self.assertEqual(pima["n_features"], 3)
        self.assertEqual(pima["n_train"], 10)
        self.assertEqual(pima["denominator"], 10)
        self.assertEqual(pima["label_counts"], {"0": 7, "1": 3})
        self.assertEqual(pima["missing_before_imputation"]["glucose"]["n_missing"], 3)
        self.assertEqual(pima["missing_before_imputation"]["glucose"]["n_native_missing"], 1)
        self.assertEqual(pima["missing_before_imputation"]["glucose"]["n_zero_sentinel"], 2)
        self.assertEqual(pima["missing_before_imputation"]["bmi"]["n_missing"], 2)
        self.assertEqual(pima["missing_before_imputation"]["bmi"]["n_native_missing"], 1)
        self.assertEqual(pima["missing_before_imputation"]["bmi"]["n_zero_sentinel"], 1)
        self.assertEqual(pima["missing_before_imputation"]["age"]["n_missing"], 0)
        self.assertEqual(pima["missing_before_imputation"]["age"]["n_zero_sentinel"], 0)

        # Verify CSV files match JSON and carry explicit denominators
        with (out_dir / "v2_train_labels.csv").open(encoding="utf-8", newline="") as f:
            label_rows = list(csv.DictReader(f))
        self.assertEqual(len(label_rows), 4)
        self.assertEqual(
            [(r["dataset"], r["label"], r["count"], r["n_train"]) for r in label_rows],
            [
                ("cleveland", "0", "6", "10"),
                ("cleveland", "1", "4", "10"),
                ("pima", "0", "7", "10"),
                ("pima", "1", "3", "10"),
            ],
        )

        with (out_dir / "v2_train_missing.csv").open(encoding="utf-8", newline="") as f:
            missing_rows = list(csv.DictReader(f))
        self.assertEqual(len(missing_rows), 7)
        by_key = {(r["dataset"], r["feature"]): r for r in missing_rows}
        self.assertEqual(by_key[("cleveland", "thalach")]["schema_version"], "v2")
        self.assertEqual(by_key[("cleveland", "thalach")]["n_source_rows"], "14")
        self.assertEqual(by_key[("cleveland", "thalach")]["n_source_cols"], "14")
        self.assertEqual(by_key[("cleveland", "thalach")]["seed"], "42")
        self.assertEqual(by_key[("cleveland", "thalach")]["n_missing"], "2")
        self.assertEqual(by_key[("cleveland", "thalach")]["n_train"], "10")
        self.assertEqual(by_key[("pima", "glucose")]["schema_version"], "v1")
        self.assertEqual(by_key[("pima", "glucose")]["n_source_rows"], "14")
        self.assertEqual(by_key[("pima", "glucose")]["n_source_cols"], "9")
        self.assertEqual(by_key[("pima", "glucose")]["n_missing"], "3")
        self.assertEqual(by_key[("pima", "glucose")]["n_native_missing"], "1")
        self.assertEqual(by_key[("pima", "glucose")]["n_zero_sentinel"], "2")
        self.assertEqual(by_key[("pima", "bmi")]["n_missing"], "2")
        self.assertEqual(by_key[("pima", "bmi")]["n_zero_sentinel"], "1")

        # Mutate ONLY test rows (labels and missing values); train summary counts must be invariant.
        clev_path_m, clev_sha_m, _, _ = self._build_synthetic_cleveland(mutate_test=True)
        pima_path_m, pima_sha_m, _, _ = self._build_synthetic_pima(mutate_test=True)
        t03_m, t04_m = self._write_manifests(
            clev_sha_m, clev_train, clev_test, pima_sha_m, pima_train, pima_test
        )
        payload_m = generate_train_summary(
            {"cleveland": clev_path_m, "pima": pima_path_m},
            out_dir=self.root / "artifacts_mutated_test",
            metadata_manifest_path=t03_m,
            split_manifest_path=t04_m,
            require_verified_release=False,
        )
        for ds in ("cleveland", "pima"):
            self.assertEqual(
                payload_m["datasets"][ds]["label_counts"],
                payload["datasets"][ds]["label_counts"],
            )
            self.assertEqual(
                payload_m["datasets"][ds]["missing_before_imputation"],
                payload["datasets"][ds]["missing_before_imputation"],
            )

    def test_deterministic_outputs(self):
        clev_path, clev_sha, clev_train, clev_test = self._build_synthetic_cleveland()
        pima_path, pima_sha, pima_train, pima_test = self._build_synthetic_pima()
        t03_path, t04_path = self._write_manifests(
            clev_sha, clev_train, clev_test, pima_sha, pima_train, pima_test
        )
        out1 = self.root / "run1"
        out2 = self.root / "run2"
        for out in (out1, out2):
            generate_train_summary(
                {"cleveland": clev_path, "pima": pima_path},
                out_dir=out,
                metadata_manifest_path=t03_path,
                split_manifest_path=t04_path,
                require_verified_release=False,
            )
        for filename in ("v2_train_summary.json", "v2_train_labels.csv", "v2_train_missing.csv"):
            self.assertEqual((out1 / filename).read_bytes(), (out2 / filename).read_bytes())

    def test_sha256_mismatch_detection(self):
        clev_path, clev_sha, clev_train, clev_test = self._build_synthetic_cleveland()
        pima_path, pima_sha, pima_train, pima_test = self._build_synthetic_pima()
        t03_path, t04_path = self._write_manifests(
            clev_sha, clev_train, clev_test, pima_sha, pima_train, pima_test
        )

        # 1. Verified release check rejects synthetic SHA even when synthetic manifests match.
        with self.assertRaises(ValueError) as ctx:
            summarize_dataset(
                "cleveland",
                clev_path,
                metadata_manifest_path=t03_path,
                split_manifest_path=t04_path,
                require_verified_release=True,
            )
        self.assertIn("verified release", str(ctx.exception))

        # 2. T03 mismatch rejected.
        bad_t03 = self.root / "bad_t03.json"
        _write_json(
            bad_t03,
            {
                "cleveland": _t03_entry("cleveland", "0" * 64),
                "pima": _t03_entry("pima", pima_sha),
            },
        )
        with self.assertRaises(ValueError) as ctx:
            summarize_dataset(
                "cleveland",
                clev_path,
                metadata_manifest_path=bad_t03,
                split_manifest_path=t04_path,
                require_verified_release=False,
            )
        self.assertIn("T03", str(ctx.exception))

        # 3. T04 mismatch rejected.
        bad_t04 = self.root / "bad_t04.json"
        _write_json(
            bad_t04,
            {
                "cleveland": _five_fold_manifest(
                    "cleveland", ["age", "bp", "chol"], "f" * 64, clev_train, clev_test
                ),
                "pima": _five_fold_manifest(
                    "pima", ["glucose", "bmi", "age"], pima_sha, pima_train, pima_test
                ),
            },
        )
        with self.assertRaises(ValueError) as ctx:
            summarize_dataset(
                "cleveland",
                clev_path,
                metadata_manifest_path=t03_path,
                split_manifest_path=bad_t04,
                require_verified_release=False,
            )
        self.assertIn("T04", str(ctx.exception))

        # 4. CLI fails cleanly on SHA mismatch without writing any partial artifacts.
        cli_out = self.root / "cli_out_should_not_exist"
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as exit_ctx:
            summary_main(
                [
                    "--cleveland",
                    str(clev_path),
                    "--pima",
                    str(pima_path),
                    "--metadata-manifest",
                    str(t03_path),
                    "--split-manifest",
                    str(t04_path),
                    "--out-dir",
                    str(cli_out),
                ]
            )
        self.assertNotEqual(exit_ctx.exception.code, 0)
        self.assertFalse(cli_out.exists())

    def test_manifest_integrity_edge_cases(self):
        clev_path, clev_sha, clev_train, clev_test = self._build_synthetic_cleveland()
        t03_path = self.root / "t03_only_clev.json"
        _write_json(t03_path, {"cleveland": _t03_entry("cleveland", clev_sha)})

        # Overlapping train and test IDs must be rejected.
        overlap_t04 = self.root / "overlap_t04.json"
        _write_json(
            overlap_t04,
            {
                "cleveland": _five_fold_manifest(
                    "cleveland",
                    ["age", "bp", "chol"],
                    clev_sha,
                    clev_train,
                    [clev_train[0], *clev_test],
                )
            },
        )
        with self.assertRaises(ValueError) as ctx:
            summarize_dataset(
                "cleveland",
                clev_path,
                metadata_manifest_path=t03_path,
                split_manifest_path=overlap_t04,
                require_verified_release=False,
            )
        self.assertIn("overlap", str(ctx.exception))

        # Incomplete partition must be rejected.
        missing_id_t04 = self.root / "missing_id_t04.json"
        _write_json(
            missing_id_t04,
            {
                "cleveland": _five_fold_manifest(
                    "cleveland",
                    ["age", "bp", "chol"],
                    clev_sha,
                    clev_train,
                    clev_test[:-1],
                )
            },
        )
        with self.assertRaises(ValueError) as ctx:
            summarize_dataset(
                "cleveland",
                clev_path,
                metadata_manifest_path=t03_path,
                split_manifest_path=missing_id_t04,
                require_verified_release=False,
            )
        self.assertIn("partition", str(ctx.exception))

        # Fold referencing a test ID must be rejected.
        bad_fold_manifest = _five_fold_manifest(
            "cleveland", ["age", "bp", "chol"], clev_sha, clev_train, clev_test
        )
        bad_fold_manifest["folds"][0]["validation_ids"].append(clev_test[0])
        bad_fold_t04 = self.root / "bad_fold_t04.json"
        _write_json(bad_fold_t04, {"cleveland": bad_fold_manifest})
        with self.assertRaises(ValueError) as ctx:
            summarize_dataset(
                "cleveland",
                clev_path,
                metadata_manifest_path=t03_path,
                split_manifest_path=bad_fold_t04,
                require_verified_release=False,
            )
        self.assertIn("fold", str(ctx.exception))

        # CLI with no dataset arguments must exit non-zero.
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as exit_ctx:
            summary_main([])
        self.assertNotEqual(exit_ctx.exception.code, 0)

    def test_all_missing_feature_single_class_and_pending_dataset(self):
        # Synthetic Cleveland where all 5 train rows have label 0 and thalach is 100% missing
        rows = [
            f"{40 + i},1,2,{120 + i},{200 + i},0,0,?,0,0.0,1,0,3,0"
            for i in range(6)
        ]
        path = self.root / "all_missing_clev.data"
        content = "\n".join(rows) + "\n"
        path.write_text(content, encoding="utf-8")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        train_ids = [f"cleveland:{i:04d}" for i in range(1, 6)]
        test_ids = ["cleveland:0006"]

        t03_path = self.root / "t03_edge.json"
        t04_path = self.root / "t04_edge.json"
        _write_json(t03_path, {"cleveland": _t03_entry("cleveland", digest)})
        _write_json(
            t04_path,
            {
                "cleveland": _five_fold_manifest(
                    "cleveland", ["age", "bp", "chol"], digest, train_ids, test_ids
                )
            },
        )

        out_dir = self.root / "edge_out"
        payload = generate_train_summary(
            {"cleveland": path},
            out_dir=out_dir,
            metadata_manifest_path=t03_path,
            split_manifest_path=t04_path,
            require_verified_release=False,
        )
        self.assertEqual(payload["pending_datasets"], ["pima"])
        clev = payload["datasets"]["cleveland"]
        self.assertEqual(clev["label_counts"], {"0": 5, "1": 0})
        self.assertEqual(clev["missing_before_imputation"]["thalach"]["n_missing"], 5)
        self.assertEqual(clev["missing_before_imputation"]["thalach"]["missing_rate"], 1.0)

        # Also test make_manifest compatibility with Pima (14 balanced rows -> 5 folds + holdout)
        # where all glucose values are native '?' and all bmi values are 0-sentinels.
        pima_rows = [
            f"1,?,70,20,80,0,0.5,{30 + i},"
            f"{'tested_negative' if i % 2 == 0 else 'tested_positive'}"
            for i in range(14)
        ]
        pima_path = self.root / "pima_all_missing_and_zero.arff"
        pima_path.write_text(PIMA_HEADER + "\n".join(pima_rows) + "\n", encoding="utf-8")
        samples, meta = load_pima(pima_path)
        manifest = make_manifest(samples, meta, seed=42)
        _write_json(t03_path, {"pima": _t03_entry("pima", meta["source"]["sha256"])})
        _write_json(t04_path, {"pima": manifest})
        pima_summary, _, _ = summarize_dataset(
            "pima",
            pima_path,
            metadata_manifest_path=t03_path,
            split_manifest_path=t04_path,
            require_verified_release=False,
        )
        n_pima_train = len(manifest["train_ids"])
        self.assertEqual(pima_summary["n_train"], n_pima_train)
        self.assertEqual(pima_summary["missing_before_imputation"]["glucose"]["n_missing"], n_pima_train)
        self.assertEqual(pima_summary["missing_before_imputation"]["glucose"]["n_native_missing"], n_pima_train)
        self.assertEqual(pima_summary["missing_before_imputation"]["glucose"]["n_zero_sentinel"], 0)
        self.assertEqual(pima_summary["missing_before_imputation"]["bmi"]["n_missing"], n_pima_train)
        self.assertEqual(pima_summary["missing_before_imputation"]["bmi"]["n_native_missing"], 0)
        self.assertEqual(pima_summary["missing_before_imputation"]["bmi"]["n_zero_sentinel"], n_pima_train)

    def test_malformed_manifest_json_structures_raise_value_error_not_type_error(self):
        clev_path, clev_sha, clev_train, clev_test = self._build_synthetic_cleveland()
        good_t03 = {"cleveland": _t03_entry("cleveland", clev_sha)}
        good_t04 = {
            "cleveland": _five_fold_manifest(
                "cleveland", ["age", "bp", "chol"], clev_sha, clev_train, clev_test
            )
        }

        bad_t03_cases = [
            ("t03_null", None),
            ("t03_list", ["cleveland"]),
            ("t03_entry_null", {"cleveland": None}),
            ("t03_entry_list", {"cleveland": ["source"]}),
            ("t03_source_null", {"cleveland": {"source": None}}),
            ("t03_source_list", {"cleveland": {"source": ["sha256"]}}),
            ("t03_dataset_mismatch", {"cleveland": _t03_entry("pima", clev_sha)}),
        ]
        for label, bad_t03_payload in bad_t03_cases:
            with self.subTest(case=label):
                t03_p = self.root / f"{label}_t03.json"
                t04_p = self.root / f"{label}_t04.json"
                _write_json(t03_p, bad_t03_payload)
                _write_json(t04_p, good_t04)
                with self.assertRaises(ValueError):
                    summarize_dataset(
                        "cleveland",
                        clev_path,
                        metadata_manifest_path=t03_p,
                        split_manifest_path=t04_p,
                        require_verified_release=False,
                    )
                stderr = io.StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as exit_ctx:
                    summary_main(
                        [
                            "--cleveland",
                            str(clev_path),
                            "--metadata-manifest",
                            str(t03_p),
                            "--split-manifest",
                            str(t04_p),
                            "--out-dir",
                            str(self.root / f"out_{label}"),
                        ]
                    )
                self.assertNotEqual(exit_ctx.exception.code, 0)

        bool_fold = _five_fold_manifest(
            "cleveland", ["age", "bp", "chol"], clev_sha, clev_train, clev_test
        )
        bool_fold["folds"][0]["fold"] = True
        unhashable_train = _five_fold_manifest(
            "cleveland", ["age", "bp", "chol"], clev_sha, clev_train, clev_test
        )
        unhashable_train["train_ids"] = [{"bad": 1}]
        unhashable_fold = _five_fold_manifest(
            "cleveland", ["age", "bp", "chol"], clev_sha, clev_train, clev_test
        )
        unhashable_fold["folds"][0]["validation_ids"] = [{"bad": 1}]

        bad_t04_cases = [
            ("t04_null", None),
            ("t04_list", ["cleveland"]),
            ("t04_entry_null", {"cleveland": None}),
            ("t04_entry_list", {"cleveland": []}),
            ("t04_bool_fold", {"cleveland": bool_fold}),
            ("t04_unhashable_train_id", {"cleveland": unhashable_train}),
            ("t04_unhashable_fold_id", {"cleveland": unhashable_fold}),
        ]
        for label, bad_t04_payload in bad_t04_cases:
            with self.subTest(case=label):
                t03_p = self.root / f"{label}_t03.json"
                t04_p = self.root / f"{label}_t04.json"
                _write_json(t03_p, good_t03)
                _write_json(t04_p, bad_t04_payload)
                with self.assertRaises(ValueError):
                    summarize_dataset(
                        "cleveland",
                        clev_path,
                        metadata_manifest_path=t03_p,
                        split_manifest_path=t04_p,
                        require_verified_release=False,
                    )

    def test_load_pima_raw_option_duplicates_and_cleveland_zero_not_sentinel(self):
        # Pima with an exact duplicate row containing 0-sentinel and native '?'
        pima_rows = [
            "1,0,70,20,80,25.0,0.4,30,tested_negative",
            "1,0,70,20,80,25.0,0.4,30,tested_negative",  # duplicate dropped before split
            "2,?,72,22,85,0,0.5,32,tested_positive",
        ] + [
            f"{i},{100 + i},70,20,80,{24.0 + i},0.4,{25 + i},"
            f"{'tested_positive' if i % 2 else 'tested_negative'}"
            for i in range(3, 15)
        ]
        pima_path = self.root / "dup_pima.arff"
        pima_path.write_text(PIMA_HEADER + "\n".join(pima_rows) + "\n", encoding="utf-8")

        std_samples, std_meta = load_pima(pima_path)
        raw_samples, raw_meta = load_pima(pima_path, convert_zero_sentinels=False)
        self.assertEqual([s.sample_id for s in std_samples], [s.sample_id for s in raw_samples])
        self.assertEqual(std_meta["source"]["sha256"], raw_meta["source"]["sha256"])
        self.assertIsNone(std_samples[0].features["glucose"])
        self.assertEqual(raw_samples[0].features["glucose"], 0.0)
        self.assertIsNone(raw_samples[1].features["glucose"])
        self.assertEqual(raw_samples[1].features["bmi"], 0.0)

        # Cleveland row with numeric thalach=0 must NOT be treated as a zero-sentinel missing value.
        clev_rows = [
            "45,1,2,120,200,0,0,0,0,0.0,1,0,3,0",
            "46,1,2,121,201,0,0,150,0,0.0,1,0,3,1",
            "47,1,2,122,202,0,0,151,0,0.0,1,0,3,0",
            "48,1,2,123,203,0,0,152,0,0.0,1,0,3,1",
            "49,1,2,124,204,0,0,153,0,0.0,1,0,3,0",
            "50,1,2,125,205,0,0,154,0,0.0,1,0,3,1",
        ]
        clev_path = self.root / "zero_thalach.data"
        clev_content = "\n".join(clev_rows) + "\n"
        clev_path.write_text(clev_content, encoding="utf-8")
        clev_sha = hashlib.sha256(clev_content.encode("utf-8")).hexdigest()
        t03_p = self.root / "t03_zero.json"
        t04_p = self.root / "t04_zero.json"
        _write_json(t03_p, {"cleveland": _t03_entry("cleveland", clev_sha)})
        _write_json(
            t04_p,
            {
                "cleveland": _five_fold_manifest(
                    "cleveland",
                    ["age", "bp", "chol"],
                    clev_sha,
                    [f"cleveland:{i:04d}" for i in range(1, 6)],
                    ["cleveland:0006"],
                )
            },
        )
        clev_summary, _, _ = summarize_dataset(
            "cleveland",
            clev_path,
            metadata_manifest_path=t03_p,
            split_manifest_path=t04_p,
            require_verified_release=False,
        )
        self.assertEqual(clev_summary["missing_before_imputation"]["thalach"]["n_missing"], 0)
        self.assertEqual(clev_summary["missing_before_imputation"]["thalach"]["n_zero_sentinel"], 0)

    def test_verified_release_canonical_filename_and_cli_pending_output(self):
        clev_path, clev_sha, clev_train, clev_test = self._build_synthetic_cleveland()
        renamed_path = self.root / "renamed_copy.csv"
        renamed_path.write_bytes(clev_path.read_bytes())
        t03_p = self.root / "t03_verified_mock.json"
        t04_p = self.root / "t04_verified_mock.json"
        _write_json(t03_p, {"cleveland": _t03_entry("cleveland", clev_sha)})
        _write_json(
            t04_p,
            {
                "cleveland": _five_fold_manifest(
                    "cleveland", ["age", "bp", "chol"], clev_sha, clev_train, clev_test
                )
            },
        )

        # Simulate verified release hash matching on a synthetic fixture under a renamed filename.
        with patch.dict(loaders.SOURCES["cleveland"], {"verified_sha256": clev_sha}):
            out1 = self.root / "canon1"
            out2 = self.root / "canon2"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                summary_main(
                    [
                        "--cleveland",
                        str(clev_path),
                        "--metadata-manifest",
                        str(t03_p),
                        "--split-manifest",
                        str(t04_p),
                        "--out-dir",
                        str(out1),
                    ]
                )
                summary_main(
                    [
                        "--cleveland",
                        str(renamed_path),
                        "--metadata-manifest",
                        str(t03_p),
                        "--split-manifest",
                        str(t04_p),
                        "--out-dir",
                        str(out2),
                    ]
                )
            for filename in ("v2_train_summary.json", "v2_train_labels.csv", "v2_train_missing.csv"):
                self.assertEqual((out1 / filename).read_bytes(), (out2 / filename).read_bytes())
            summary_json = json.loads((out2 / "v2_train_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_json["datasets"]["cleveland"]["source"]["file"], "processed.cleveland.data")
            self.assertIn("[pima] pending (source file not provided)", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
