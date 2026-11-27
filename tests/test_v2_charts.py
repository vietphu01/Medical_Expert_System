"""Verify V2-05 pandas/Matplotlib chart generation, CSV cross-checks, V1-only mode, and Flask #models integration."""

from contextlib import chdir
import hashlib
from html.parser import HTMLParser
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from scripts import v2_build_charts


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_JS = ROOT / "medical_expert/web/static/workspace.js"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class _DomNode:
    def __init__(self, tag, attrs, parent=None):
        self.tag = tag
        self.attrs = dict(attrs)
        self.parent = parent
        self.children = []
        self.text_parts = []

    @property
    def classes(self):
        return set(self.attrs.get("class", "").split())

    def text(self):
        parts = list(self.text_parts)
        for child in self.children:
            parts.append(child.text())
        return " ".join(" ".join(parts).split())

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


class _DomBuilder(HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = _DomNode("document", {})
        self._stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = _DomNode(tag, attrs, parent=self._stack[-1])
        self._stack[-1].children.append(node)
        if tag not in self.VOID:
            self._stack.append(node)

    def handle_startendtag(self, tag, attrs):
        node = _DomNode(tag, attrs, parent=self._stack[-1])
        self._stack[-1].children.append(node)

    def handle_endtag(self, tag):
        for idx in range(len(self._stack) - 1, 0, -1):
            if self._stack[idx].tag == tag:
                del self._stack[idx:]
                break

    def handle_data(self, data):
        if data:
            self._stack[-1].text_parts.append(data)


def parse_html(markup):
    builder = _DomBuilder()
    builder.feed(markup)
    return builder.root


def by_id(root, element_id):
    return next((n for n in root.walk() if n.attrs.get("id") == element_id), None)


def find_all(root, predicate):
    return [n for n in root.walk() if predicate(n)]


class V2ChartBuilderTests(unittest.TestCase):
    def test_full_build_into_temp_dir_is_reproducible_and_matches_source_csvs(self):
        with TemporaryDirectory() as tmp1_str, TemporaryDirectory() as tmp2_str:
            tmp1 = Path(tmp1_str)
            tmp2 = Path(tmp2_str)
            charts1, art1 = tmp1 / "charts", tmp1 / "artifacts"
            charts2, art2 = tmp2 / "charts", tmp2 / "artifacts"

            rc1 = v2_build_charts.main([
                "--charts-dir", str(charts1),
                "--artifacts-dir", str(art1),
            ])
            rc2 = v2_build_charts.main([
                "--charts-dir", str(charts2),
                "--artifacts-dir", str(art2),
            ])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)

            # Byte-for-byte reproducibility across PNGs, CSVs, and manifest JSON
            for name in (
                v2_build_charts.FIG1_PNG,
                v2_build_charts.FIG2_PNG,
                v2_build_charts.FIG3_PNG,
            ):
                p1, p2 = charts1 / name, charts2 / name
                self.assertTrue(p1.exists(), f"Missing generated PNG: {name}")
                raw1, raw2 = p1.read_bytes(), p2.read_bytes()
                self.assertTrue(raw1.startswith(PNG_SIGNATURE))
                self.assertEqual(raw1, raw2, f"Non-deterministic PNG bytes for {name}")

            for name in (
                v2_build_charts.PIMA_CV_FILENAME,
                v2_build_charts.PIMA_HOLDOUT_FILENAME,
                v2_build_charts.MANIFEST_FILENAME,
            ):
                self.assertEqual((art1 / name).read_bytes(), (art2 / name).read_bytes())

            manifest = json.loads((art1 / v2_build_charts.MANIFEST_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(manifest["task"], "V2-05")
            self.assertEqual(manifest["mode"], "full")
            self.assertEqual(manifest["reproduction_command"], ".venv/bin/python -B -m scripts.v2_build_charts")
            self.assertEqual(len(manifest["figures"]), 3)

            figs = {f["id"]: f for f in manifest["figures"]}

            # Cross-verify Figure 1 points against synced CSV
            pima_cv_df = pd.read_csv(art1 / v2_build_charts.PIMA_CV_FILENAME).set_index("variant")
            fig1 = figs["pima_v1_model_selection"]
            self.assertEqual(fig1["status"], "ready")
            self.assertEqual(fig1["selected_variant"], "knn")
            if fig1["cv_crosscheck_max_abs_diff"] is not None:
                self.assertLessEqual(fig1["cv_crosscheck_max_abs_diff"], 1e-12)
            fig1_models = {m["variant"]: m for m in fig1["models"]}
            self.assertAlmostEqual(fig1_models["knn"]["f1_mean"], 0.665459843648802, places=9)
            self.assertAlmostEqual(fig1_models["knn"]["f1_std"], 0.06441406287689541, places=9)
            self.assertAlmostEqual(fig1_models["knn"]["f1_mean"], float(pima_cv_df.loc["knn", "f1_mean"]), places=12)
            self.assertAlmostEqual(fig1_models["tree"]["f1_mean"], float(pima_cv_df.loc["tree", "f1_mean"]), places=12)
            self.assertEqual(fig1_models["majority"]["f1_mean"], 0.0)
            self.assertEqual(
                fig1["image_sha256"],
                hashlib.sha256((charts1 / v2_build_charts.FIG1_PNG).read_bytes()).hexdigest(),
            )

            # Cross-verify Figure 2 points against synced holdout CSV (FN 30->14, FP 19->31, F1 0.495->0.640)
            pima_ho_df = pd.read_csv(art1 / v2_build_charts.PIMA_HOLDOUT_FILENAME).set_index("variant")
            fig2 = figs["pima_v1_rule_impact"]
            self.assertEqual(fig2["status"], "ready")
            self.assertEqual(fig2["variants"]["ml"]["fn"], int(pima_ho_df.loc["ml", "fn"]))
            self.assertEqual(fig2["variants"]["ml"]["fn"], 30)
            self.assertEqual(fig2["variants"]["combined_new"]["fn"], 14)
            self.assertEqual(fig2["variants"]["delta"]["fn"], -16)
            self.assertEqual(fig2["variants"]["ml"]["fp"], 19)
            self.assertEqual(fig2["variants"]["combined_new"]["fp"], 31)
            self.assertEqual(fig2["variants"]["delta"]["fp"], 12)
            self.assertEqual(fig2["variants"]["ml"]["tp"], 24)
            self.assertEqual(fig2["variants"]["combined_new"]["tp"], 40)
            self.assertEqual(fig2["variants"]["ml"]["tn"], 81)
            self.assertEqual(fig2["variants"]["combined_new"]["tn"], 69)
            self.assertAlmostEqual(fig2["variants"]["ml"]["f1"], 0.4948453608247423, places=9)
            self.assertAlmostEqual(fig2["variants"]["combined_new"]["f1"], 0.64, places=9)

            # Cross-verify Figure 3 points against V2-04 Cleveland folds CSV
            clev_df = pd.read_csv(v2_build_charts.DEFAULT_CLEVELAND_FOLDS).set_index("fold")
            fig3 = figs["cleveland_v2_ab_folds"]
            self.assertEqual(fig3["status"], "ready")
            self.assertEqual(len(fig3["folds"]), 5)
            f_by_num = {f["fold"]: f for f in fig3["folds"]}
            for fold_num in range(1, 6):
                self.assertAlmostEqual(f_by_num[fold_num]["f1_a"], float(clev_df.loc[fold_num, "f1_a"]), places=12)
                self.assertAlmostEqual(f_by_num[fold_num]["f1_b"], float(clev_df.loc[fold_num, "f1_b"]), places=12)
                self.assertEqual(f_by_num[fold_num]["fp_b"], int(clev_df.loc[fold_num, "fp_b"]))
                self.assertEqual(f_by_num[fold_num]["fn_b"], int(clev_df.loc[fold_num, "fn_b"]))
            self.assertAlmostEqual(f_by_num[1]["f1_a"], 0.6363636363636364, places=9)
            self.assertAlmostEqual(f_by_num[1]["f1_b"], 0.7111111111111111, places=9)
            self.assertAlmostEqual(f_by_num[5]["f1_a"], 0.5714285714285714, places=9)
            self.assertAlmostEqual(f_by_num[5]["f1_b"], 0.4878048780487805, places=9)
            self.assertAlmostEqual(f_by_num[5]["delta_f1"], -0.08362369337979092, places=9)
            self.assertAlmostEqual(fig3["summary"]["f1_a_mean"], 0.5868464868464869, places=9)
            self.assertAlmostEqual(fig3["summary"]["f1_b_mean"], 0.616417474553683, places=9)
            self.assertEqual(fig3["summary"]["fold_outcomes"], {"b_wins": 4, "b_losses": 1, "ties": 0})
            self.assertEqual(fig3["summary"]["pooled"]["fp_a"], 38)
            self.assertEqual(fig3["summary"]["pooled"]["fp_b"], 38)
            self.assertEqual(fig3["summary"]["pooled"]["fn_a"], 49)
            self.assertEqual(fig3["summary"]["pooled"]["fn_b"], 44)

    def test_clean_checkout_fallback_without_results_dir_builds_all_three_charts(self):
        with TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            charts_dir = tmp / "charts"
            artifacts_dir = tmp / "artifacts"
            manifest = v2_build_charts.build_all_charts(
                t06_metrics=tmp / "missing_t06.csv",
                t10_metrics=tmp / "missing_t10.csv",
                charts_dir=charts_dir,
                artifacts_dir=artifacts_dir,
            )
            self.assertEqual(manifest["mode"], "full")
            self.assertTrue((charts_dir / v2_build_charts.FIG1_PNG).exists())
            self.assertTrue((charts_dir / v2_build_charts.FIG2_PNG).exists())
            self.assertTrue((charts_dir / v2_build_charts.FIG3_PNG).exists())
            figs = {f["id"]: f for f in manifest["figures"]}
            self.assertAlmostEqual(
                next(m["f1_mean"] for m in figs["pima_v1_model_selection"]["models"] if m["variant"] == "knn"),
                0.665459843648802,
                places=9,
            )
            self.assertEqual(figs["pima_v1_rule_impact"]["variants"]["delta"]["fn"], -16)

    def test_modifying_source_csv_row_changes_manifest_and_rendered_png(self):
        """Directly prove plots are data-driven from CSV via pandas, not hardcoded."""
        with TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            base_charts, base_art = tmp / "base_c", tmp / "base_a"
            mod_charts, mod_art = tmp / "mod_c", tmp / "mod_a"

            base_manifest = v2_build_charts.build_all_charts(
                charts_dir=base_charts, artifacts_dir=base_art
            )

            # Mutate one row in a temp copy of Cleveland folds CSV and Pima CV CSV
            clev_mod = pd.read_csv(v2_build_charts.DEFAULT_CLEVELAND_FOLDS)
            clev_mod.loc[clev_mod["fold"] == 1, "f1_b"] = 0.8000
            clev_mod_path = tmp / "clev_mod.csv"
            clev_mod.to_csv(clev_mod_path, index=False)

            pima_mod = pd.read_csv(base_art / v2_build_charts.PIMA_CV_FILENAME)
            pima_mod.loc[pima_mod["variant"] == "logistic", "f1_mean"] = 0.6500
            pima_mod_path = tmp / "pima_mod.csv"
            pima_mod.to_csv(pima_mod_path, index=False)

            mod_manifest = v2_build_charts.build_all_charts(
                pima_cv_csv=pima_mod_path,
                cleveland_folds=clev_mod_path,
                cleveland_summary=None,
                charts_dir=mod_charts,
                artifacts_dir=mod_art,
            )

            base_figs = {f["id"]: f for f in base_manifest["figures"]}
            mod_figs = {f["id"]: f for f in mod_manifest["figures"]}

            self.assertNotEqual(
                base_figs["pima_v1_model_selection"]["image_sha256"],
                mod_figs["pima_v1_model_selection"]["image_sha256"],
            )
            self.assertNotEqual(
                base_figs["cleveland_v2_ab_folds"]["image_sha256"],
                mod_figs["cleveland_v2_ab_folds"]["image_sha256"],
            )
            mod_log = next(
                m for m in mod_figs["pima_v1_model_selection"]["models"] if m["variant"] == "logistic"
            )
            self.assertAlmostEqual(mod_log["f1_mean"], 0.6500, places=6)
            mod_f1 = next(f for f in mod_figs["cleveland_v2_ab_folds"]["folds"] if f["fold"] == 1)
            self.assertAlmostEqual(mod_f1["f1_b"], 0.8000, places=6)

    def test_graceful_v1_only_mode_when_cleveland_source_is_missing_or_disabled(self):
        with TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            charts_dir = tmp / "charts"
            artifacts_dir = tmp / "artifacts"
            charts_dir.mkdir()
            # Pre-seed stale Figure 3 PNG to ensure V1-only run cleans it up
            stale_fig3 = charts_dir / v2_build_charts.FIG3_PNG
            stale_fig3.write_bytes(b"stale")

            rc = v2_build_charts.main([
                "--cleveland-folds", str(tmp / "does_not_exist.csv"),
                "--charts-dir", str(charts_dir),
                "--artifacts-dir", str(artifacts_dir),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((charts_dir / v2_build_charts.FIG1_PNG).exists())
            self.assertTrue((charts_dir / v2_build_charts.FIG2_PNG).exists())
            self.assertFalse(stale_fig3.exists())

            manifest = json.loads((artifacts_dir / v2_build_charts.MANIFEST_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(manifest["mode"], "v1_only")
            figs = {f["id"]: f for f in manifest["figures"]}
            self.assertEqual(figs["pima_v1_model_selection"]["status"], "ready")
            self.assertEqual(figs["pima_v1_rule_impact"]["status"], "ready")
            self.assertEqual(figs["cleveland_v2_ab_folds"]["status"], "pending_source")
            self.assertIsNone(figs["cleveland_v2_ab_folds"]["image_url"])
            self.assertTrue(figs["cleveland_v2_ab_folds"]["pending_reason"])

            # Also verify explicit --v1-only flag
            rc2 = v2_build_charts.main([
                "--v1-only",
                "--charts-dir", str(charts_dir),
                "--artifacts-dir", str(artifacts_dir),
            ])
            self.assertEqual(rc2, 0)
            manifest2 = json.loads((artifacts_dir / v2_build_charts.MANIFEST_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(manifest2["mode"], "v1_only")

    def test_corrupt_cleveland_csv_raises_value_error(self):
        with TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            bad_csv = tmp / "bad_clev.csv"
            bad_csv.write_text("fold,f1_a\n1,0.5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                v2_build_charts.build_all_charts(
                    cleveland_folds=bad_csv,
                    charts_dir=tmp / "charts",
                    artifacts_dir=tmp / "artifacts",
                )

            dup_df = pd.read_csv(v2_build_charts.DEFAULT_CLEVELAND_FOLDS)
            dup_df.loc[4, "fold"] = 1
            dup_csv = tmp / "dup_clev.csv"
            dup_df.to_csv(dup_csv, index=False)
            with self.assertRaises(ValueError):
                v2_build_charts.build_all_charts(
                    cleveland_folds=dup_csv,
                    charts_dir=tmp / "charts",
                    artifacts_dir=tmp / "artifacts",
                )

    def test_explicit_pima_cv_recomputes_winner_and_parses_string_booleans(self):
        with TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            base_df = pd.read_csv(v2_build_charts.DEFAULT_ARTIFACTS_DIR / v2_build_charts.PIMA_CV_FILENAME)

            # 1. All is_selected=False must not raise IndexError and must still pick knn
            df_none = base_df.copy()
            df_none["is_selected"] = False
            p_none = tmp / "pima_none.csv"
            df_none.to_csv(p_none, index=False)
            m_none = v2_build_charts.build_all_charts(
                pima_cv_csv=p_none,
                v1_only=True,
                charts_dir=tmp / "c1",
                artifacts_dir=tmp / "a1",
            )
            self.assertEqual(m_none["figures"][0]["selected_variant"], "knn")

            # 2. Raising logistic above knn recomputes winner, highlight, and alt_text
            df_flip = base_df.copy()
            df_flip.loc[df_flip["variant"] == "logistic", "f1_mean"] = 0.8900
            df_flip.loc[df_flip["variant"] == "logistic", "f1_std"] = 0.0400
            df_flip["is_baseline"] = df_flip["is_baseline"].map(lambda v: "true" if v else "false")
            df_flip.loc[0, "is_baseline"] = "no"
            p_flip = tmp / "pima_flip.csv"
            df_flip.to_csv(p_flip, index=False)
            m_flip = v2_build_charts.build_all_charts(
                pima_cv_csv=p_flip,
                v1_only=True,
                charts_dir=tmp / "c2",
                artifacts_dir=tmp / "a2",
            )
            fig1 = m_flip["figures"][0]
            self.assertEqual(fig1["selected_variant"], "logistic")
            self.assertEqual(fig1["models"][0]["variant"], "logistic")
            self.assertTrue(fig1["models"][0]["is_selected"])
            self.assertEqual(sum(1 for m in fig1["models"] if m["is_baseline"]), 1)
            self.assertIn("Logistic Regression dẫn đầu với F1 = 0.8900", fig1["highlights"][0])
            self.assertIn("Logistic Regression đạt 0.8900", fig1["alt_text"])

            # 3. Invalid boolean string raises ValueError
            df_badbool = base_df.copy()
            df_badbool["is_baseline"] = "maybe"
            p_bad = tmp / "pima_badbool.csv"
            df_badbool.to_csv(p_bad, index=False)
            with self.assertRaises(ValueError):
                v2_build_charts.build_all_charts(
                    pima_cv_csv=p_bad,
                    v1_only=True,
                    charts_dir=tmp / "c3",
                    artifacts_dir=tmp / "a3",
                )

    def test_holdout_csv_validation_and_reversed_direction_highlights(self):
        with TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            base_ho = pd.read_csv(v2_build_charts.DEFAULT_ARTIFACTS_DIR / v2_build_charts.PIMA_HOLDOUT_FILENAME)

            # Missing required variant raises ValueError (not KeyError)
            bad_ho = base_ho[base_ho["variant"] != "ml"]
            p_bad = tmp / "ho_missing_ml.csv"
            bad_ho.to_csv(p_bad, index=False)
            with self.assertRaises(ValueError):
                v2_build_charts.build_all_charts(
                    pima_holdout_csv=p_bad,
                    v1_only=True,
                    charts_dir=tmp / "c1",
                    artifacts_dir=tmp / "a1",
                )

            # Reversed counts (FN worsens, FP improves, precision drops) produce truthful wording and valid PNG
            rev_ho = base_ho.copy()
            rev_ho.loc[rev_ho["variant"] == "combined_new", ["tp", "fn", "fp", "tn"]] = [18, 36, 11, 89]
            rev_ho.loc[rev_ho["variant"] == "combined_new", ["f1", "recall", "precision"]] = [0.434, 0.333, 0.500]
            p_rev = tmp / "ho_rev.csv"
            rev_ho.to_csv(p_rev, index=False)
            m_rev = v2_build_charts.build_all_charts(
                pima_holdout_csv=p_rev,
                v1_only=True,
                charts_dir=tmp / "c2",
                artifacts_dir=tmp / "a2",
            )
            fig2 = m_rev["figures"][1]
            self.assertIn("bỏ sót dương FN tăng từ 30 lên 36 (+6 ca)", fig2["highlights"][0])
            self.assertIn("dương giả FP giảm từ 19 xuống 11 (-8 ca)", fig2["highlights"][1])
            self.assertIn("F1 holdout giảm từ 0.495 xuống 0.434", fig2["highlights"][2])
            self.assertTrue((tmp / "c2" / v2_build_charts.FIG2_PNG).read_bytes().startswith(PNG_SIGNATURE))

    def test_cleveland_edited_csv_rejects_stale_summary_and_handles_ties_negatives_and_extremes(self):
        with TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            base_clev = pd.read_csv(v2_build_charts.DEFAULT_CLEVELAND_FOLDS)

            # 1. All negative edited CSV WITHOUT overriding cleveland_summary must ignore stale V2-04 JSON prose
            neg_df = base_clev.copy()
            neg_df["f1_b"] = neg_df["f1_a"] - 0.10
            p_neg = tmp / "clev_neg.csv"
            neg_df.to_csv(p_neg, index=False)
            m_neg = v2_build_charts.build_all_charts(
                cleveland_folds=p_neg,
                charts_dir=tmp / "c_neg",
                artifacts_dir=tmp / "a_neg",
            )
            fig3_neg = m_neg["figures"][2]
            self.assertEqual(fig3_neg["summary"]["fold_outcomes"], {"b_wins": 0, "b_losses": 5, "ties": 0})
            self.assertIn("-0.1000", fig3_neg["summary"]["conclusion_vi"])
            self.assertNotIn("0.6164", fig3_neg["summary"]["conclusion_vi"])

            # 2. All 5 folds tied (0W/0L/5T) must not report losses and must mention ties cleanly
            tie_df = base_clev.copy()
            tie_df["f1_b"] = tie_df["f1_a"]
            tie_df["recall_b"] = tie_df["recall_a"]
            p_tie = tmp / "clev_tie.csv"
            tie_df.to_csv(p_tie, index=False)
            m_tie = v2_build_charts.build_all_charts(
                cleveland_folds=p_tie,
                charts_dir=tmp / "c_tie",
                artifacts_dir=tmp / "a_tie",
            )
            fig3_tie = m_tie["figures"][2]
            self.assertEqual(fig3_tie["summary"]["fold_outcomes"], {"b_wins": 0, "b_losses": 0, "ties": 5})
            self.assertIn("0 fold giảm", fig3_tie["legend_note"])
            self.assertIn("5 fold", fig3_tie["legend_note"])
            self.assertTrue((tmp / "c_tie" / v2_build_charts.FIG3_PNG).read_bytes().startswith(PNG_SIGNATURE))

            # 3. Extreme values near 0.04 and 0.99 render cleanly without clipping/error
            ext_df = base_clev.copy()
            ext_df["f1_a"] = [0.05, 0.06, 0.07, 0.94, 0.96]
            ext_df["f1_b"] = [0.04, 0.08, 0.09, 0.96, 0.99]
            p_ext = tmp / "clev_ext.csv"
            ext_df.to_csv(p_ext, index=False)
            m_ext = v2_build_charts.build_all_charts(
                cleveland_folds=p_ext,
                charts_dir=tmp / "c_ext",
                artifacts_dir=tmp / "a_ext",
            )
            self.assertEqual(m_ext["figures"][2]["status"], "ready")
            self.assertTrue((tmp / "c_ext" / v2_build_charts.FIG3_PNG).read_bytes().startswith(PNG_SIGNATURE))

    def test_spread_label_positions_centers_clusters_and_respects_bounds(self):
        # Clustered Cleveland variant A values should center around cluster mean rather than shoving F1 upward
        vals = [0.6364, 0.5714, 0.5909, 0.5641, 0.5714]
        out = v2_build_charts._spread_label_positions(vals, min_gap=0.028, ymin=0.44, ymax=0.76)
        self.assertEqual(len(out), 5)
        for y in out:
            self.assertGreaterEqual(y, 0.44 - 1e-9)
            self.assertLessEqual(y, 0.76 + 1e-9)
        sorted_out = sorted(out)
        for i in range(1, len(sorted_out)):
            self.assertGreaterEqual(sorted_out[i] - sorted_out[i - 1], 0.028 - 1e-9)
        # F1 (index 0, value 0.6364) stays close to 0.6364 rather than getting pushed to ~0.69
        self.assertLess(abs(out[0] - vals[0]), 0.015)

        # Tight range fallback evenly distributes inside [ymin, ymax]
        tight = v2_build_charts._spread_label_positions([0.5, 0.5, 0.5, 0.5], min_gap=0.10, ymin=0.45, ymax=0.55)
        self.assertAlmostEqual(min(tight), 0.45, places=6)
        self.assertAlmostEqual(max(tight), 0.55, places=6)


class V2CommittedChartsSyncTests(unittest.TestCase):
    def test_committed_manifest_csvs_and_static_pngs_are_in_sync(self):
        manifest_path = ROOT / "docs/v2/artifacts/v2_charts_manifest.json"
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["mode"], "full")

        for fig in manifest["figures"]:
            self.assertEqual(fig["status"], "ready")
            img_path = ROOT / fig["image_path"]
            csv_path = ROOT / fig["source_csv"]
            self.assertTrue(img_path.exists(), f"Missing static chart: {img_path}")
            self.assertTrue(csv_path.exists(), f"Missing source CSV: {csv_path}")
            raw = img_path.read_bytes()
            self.assertTrue(raw.startswith(PNG_SIGNATURE))
            self.assertEqual(hashlib.sha256(raw).hexdigest(), fig["image_sha256"])
            width, height = v2_build_charts._png_dimensions(img_path)
            self.assertEqual(width, fig["image_width"])
            self.assertEqual(height, fig["image_height"])


class V2ChartsWebIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.startup_db = cls.directory / "startup.db"
        spec = importlib.util.spec_from_file_location("v2_charts_test_app", ROOT / "medical_expert/web/app.py")
        cls.module = importlib.util.module_from_spec(spec)
        with chdir(cls.directory), patch.dict(os.environ, MEDICAL_HISTORY_DB=str(cls.startup_db)):
            spec.loader.exec_module(cls.module)
        cls.module.app.template_folder = str(ROOT / "medical_expert/web/templates")
        cls.module.app.static_folder = str(ROOT / "medical_expert/web/static")

    def setUp(self):
        self.enterContext(chdir(self.directory))
        db_dir = Path(self.enterContext(TemporaryDirectory()))
        self.db_path = db_dir / "history.db"
        self.enterContext(
            patch.dict(
                self.module.app.config,
                DATABASE=str(self.db_path),
                V2_ARTIFACTS_DIR=str(ROOT / "docs/v2/artifacts"),
            )
        )
        self.module.init_db()
        models = {
            "cleveland": Mock(variant="gaussian_nb", score=Mock(return_value=0.55)),
            "pima": Mock(variant="knn", score=Mock(return_value=1 / 7)),
            "ilpd": Mock(variant="logistic", score=Mock(return_value=0.62)),
            "ckd": Mock(variant="tree", score=Mock(return_value=0.35)),
        }
        self.enterContext(patch.dict(self.module.MODELS, models, clear=True))
        self.client = self.module.app.test_client()

    def test_static_chart_pngs_and_experiments_api_serve_cleanly_offline(self):
        for filename in (
            v2_build_charts.FIG1_PNG,
            v2_build_charts.FIG2_PNG,
            v2_build_charts.FIG3_PNG,
        ):
            with self.client.get(f"/static/charts/{filename}") as res:
                self.assertEqual(res.status_code, 200, f"Expected 200 for /static/charts/{filename}")
                self.assertEqual(res.mimetype, "image/png")
                self.assertTrue(res.data.startswith(PNG_SIGNATURE))
                self.assertGreater(len(res.data), 10_000)

        with self.client.get("/api/experiments/v2") as api_res:
            self.assertEqual(api_res.status_code, 200)
            payload = api_res.get_json()
            self.assertEqual(payload["mode"], "full")
            self.assertEqual(len(payload["figures"]), 3)
            self.assertEqual(payload["train_data_reference"]["status"], "ready")

    def test_models_section_html_renders_three_figures_metadata_sources_and_tables(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        dom = parse_html(res.get_data(as_text=True))

        models_sec = by_id(dom, "models")
        self.assertIsNotNone(models_sec)

        # Existing interactive CV comparison + ID3 tree elements remain intact
        for existing_id in ("modelStatus", "modelChart", "modelTable", "treeSection", "chartMetricSwitcher"):
            self.assertIsNotNone(by_id(models_sec, existing_id), f"Missing existing #{existing_id}")

        v2_sec = by_id(models_sec, "v2Experiments")
        self.assertIsNotNone(v2_sec)
        self.assertIn("Đủ 3 hình", by_id(v2_sec, "v2ExperimentsModeBadge").text())

        # All 3 figure cards and local PNGs with width, height, alt
        expected_cards = [
            ("figPimaV1Selection", "/static/charts/v2_pima_v1_model_selection.png", "v2_pima_v1_cv_models.csv"),
            ("figPimaV1RuleImpact", "/static/charts/v2_pima_v1_rule_impact.png", "v2_pima_v1_holdout_counts.csv"),
            ("figClevelandV2AB", "/static/charts/v2_cleveland_v2_ab_folds.png", "v2_cleveland_ab_folds.csv"),
        ]
        for card_id, expected_src, expected_csv in expected_cards:
            card = by_id(v2_sec, card_id)
            self.assertIsNotNone(card, f"Missing figure card #{card_id}")
            imgs = find_all(card, lambda n: n.tag == "img")
            self.assertEqual(len(imgs), 1, f"Expected 1 <img> in #{card_id}")
            img = imgs[0]
            self.assertEqual(img.attrs.get("src"), expected_src)
            self.assertTrue(int(img.attrs.get("width", "0")) > 0)
            self.assertTrue(int(img.attrs.get("height", "0")) > 0)
            self.assertTrue(len(img.attrs.get("alt", "").strip()) > 20)

            card_text = card.text()
            self.assertIn("Bộ dữ liệu:", card_text)
            self.assertIn("Phiên bản:", card_text)
            self.assertIn("Tập chia:", card_text)
            self.assertIn("Cách đọc trục:", card_text)
            self.assertIn("Chú giải:", card_text)
            self.assertIn(expected_csv, card_text)
            self.assertIn(".venv/bin/python -B -m scripts.v2_build_charts", card_text)

        # Cross-verify key numeric values inside accompanying HTML tables
        pima_cv_table = by_id(v2_sec, "v2PimaCvTable")
        self.assertIsNotNone(pima_cv_table)
        pima_cv_text = pima_cv_table.text()
        self.assertIn("0.6655 ± 0.0644", pima_cv_text)
        self.assertIn("0.6552 ± 0.1022", pima_cv_text)
        self.assertIn("0.0000 ± 0.0000", pima_cv_text)

        pima_ho_table = by_id(v2_sec, "v2PimaHoldoutTable")
        self.assertIsNotNone(pima_ho_table)
        pima_ho_text = pima_ho_table.text()
        for snippet in ("30", "14", "-16", "19", "31", "+12", "0.495", "0.640"):
            self.assertIn(snippet, pima_ho_text)

        clev_table = by_id(v2_sec, "v2ClevelandAbTable")
        self.assertIsNotNone(clev_table)
        clev_text = clev_table.text()
        for snippet in (
            "0.6364", "0.7111", "+0.0747",
            "0.5714", "0.4878", "-0.0836",
            "0.5868 ± 0.0263", "0.6164 ± 0.0768",
            "4W/1L/0T", "38 → 38", "49 → 44", "0.5589", "0.6036",
        ):
            self.assertIn(snippet, clev_text)

        # V2-01 train summary reference tables
        labels_table = by_id(v2_sec, "v2TrainLabelsTable")
        missing_table = by_id(v2_sec, "v2TrainMissingTable")
        self.assertIsNotNone(labels_table)
        self.assertIsNotNone(missing_table)
        self.assertIn("131 / 242", labels_table.text())
        self.assertIn("400 / 614", labels_table.text())
        self.assertIn("4 / 614", missing_table.text())
        self.assertIn("10 / 614", missing_table.text())

    def test_v1_only_manifest_renders_pending_state_for_cleveland_without_broken_img(self):
        with TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            v2_build_charts.build_all_charts(
                v1_only=True,
                charts_dir=tmp / "charts",
                artifacts_dir=tmp / "artifacts",
            )
            with patch.dict(self.module.app.config, V2_ARTIFACTS_DIR=str(tmp / "artifacts")):
                api_res = self.client.get("/api/experiments/v2")
                self.assertEqual(api_res.status_code, 200)
                self.assertEqual(api_res.get_json()["mode"], "v1_only")

                res = self.client.get("/")
                self.assertEqual(res.status_code, 200)
                dom = parse_html(res.get_data(as_text=True))
                self.assertIn("Đã giao phần V1", by_id(dom, "v2ExperimentsModeBadge").text())

                # Hình 1 and Hình 2 remain rendered with images
                self.assertEqual(len(find_all(by_id(dom, "figPimaV1Selection"), lambda n: n.tag == "img")), 1)
                self.assertEqual(len(find_all(by_id(dom, "figPimaV1RuleImpact"), lambda n: n.tag == "img")), 1)

                # Hình 3 shows graceful pending notice with 0 broken <img>
                clev_card = by_id(dom, "figClevelandV2AB")
                self.assertIsNotNone(clev_card)
                self.assertEqual(len(find_all(clev_card, lambda n: n.tag == "img")), 0)
                pending = by_id(clev_card, "v2ClevelandPendingNotice")
                self.assertIsNotNone(pending)
                self.assertIn("Chờ dữ liệu", pending.text())

    def test_missing_or_malformed_manifest_degrades_gracefully_without_500(self):
        with TemporaryDirectory() as empty_dir:
            with patch.dict(self.module.app.config, V2_ARTIFACTS_DIR=empty_dir):
                res = self.client.get("/")
                self.assertEqual(res.status_code, 200)
                dom = parse_html(res.get_data(as_text=True))
                self.assertIn("Chưa tìm thấy manifest đồ thị V2", dom.text())
                self.assertIsNone(by_id(dom, "v2ExpFilterGroup"))

                api_res = self.client.get("/api/experiments/v2")
                self.assertEqual(api_res.status_code, 404)

            for bad_payload in (
                json.dumps({"mode": "full", "figures": [], "train_data_reference": None, "libraries": None}),
                "{not valid json",
            ):
                (Path(empty_dir) / v2_build_charts.MANIFEST_FILENAME).write_text(bad_payload, encoding="utf-8")
                with patch.dict(self.module.app.config, V2_ARTIFACTS_DIR=empty_dir):
                    res = self.client.get("/")
                    self.assertEqual(res.status_code, 200)

    def test_html_reflects_dynamic_holdout_signs_neutral_ties_and_deduplicated_sources(self):
        with TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            rev_ho = pd.read_csv(v2_build_charts.DEFAULT_ARTIFACTS_DIR / v2_build_charts.PIMA_HOLDOUT_FILENAME)
            rev_ho.loc[rev_ho["variant"] == "combined_new", ["tp", "fn", "fp", "tn"]] = [18, 36, 11, 89]
            rev_ho.loc[rev_ho["variant"] == "combined_new", ["f1", "recall", "precision"]] = [0.434, 0.333, 0.500]
            ho_path = tmp / v2_build_charts.PIMA_HOLDOUT_FILENAME
            rev_ho.to_csv(ho_path, index=False)

            tie_clev = pd.read_csv(v2_build_charts.DEFAULT_CLEVELAND_FOLDS)
            tie_clev["f1_b"] = tie_clev["f1_a"]
            clev_path = tmp / "tie_clev.csv"
            tie_clev.to_csv(clev_path, index=False)

            art_dir = tmp / "artifacts"
            v2_build_charts.build_all_charts(
                pima_holdout_csv=ho_path,
                cleveland_folds=clev_path,
                charts_dir=tmp / "charts",
                artifacts_dir=art_dir,
            )
            with patch.dict(self.module.app.config, V2_ARTIFACTS_DIR=str(art_dir)):
                res = self.client.get("/")
                self.assertEqual(res.status_code, 200)
                dom = parse_html(res.get_data(as_text=True))

                # Reversed holdout delta: FN (+6) is adverse, FP (-8) is good
                ho_table = by_id(dom, "v2PimaHoldoutTable")
                summary_row = find_all(ho_table, lambda n: n.tag == "tr" and "v2-summary-row" in n.classes)[0]
                tds = find_all(summary_row, lambda n: n.tag == "td")
                self.assertIn("v2-val-adverse", tds[0].classes)
                self.assertIn("v2-val-good", tds[1].classes)

                # Deduplicated source_csv when upstream_source == source_csv
                fig2_footer = find_all(by_id(dom, "figPimaV1RuleImpact"), lambda n: n.tag == "footer")[0].text()
                self.assertEqual(fig2_footer.count(v2_build_charts.PIMA_HOLDOUT_FILENAME), 1)

                # Tied Cleveland folds are neither adverse nor good
                clev_table = by_id(dom, "v2ClevelandAbTable")
                tbody = find_all(clev_table, lambda n: n.tag == "tbody")[0]
                for tr in find_all(tbody, lambda n: n.tag == "tr"):
                    self.assertNotIn("is-adverse-row", tr.classes)
                    delta_td = find_all(tr, lambda n: n.tag == "td")[3]
                    self.assertNotIn("v2-val-good", delta_td.classes)
                    self.assertNotIn("v2-val-adverse", delta_td.classes)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class V2ChartsClientScriptTests(unittest.TestCase):
    def test_v2_experiment_filter_buttons_and_anchor_reset_in_workspace_js(self):
        harness = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function makeNode(tag, {id = '', classes = [], attrs = {}, dataset = {}, parent = null} = {}) {
    const classSet = new Set(classes);
    const listeners = {};
    const node = {
        tag, id, attrs: {...attrs}, dataset: {...dataset}, parent, children: [],
        hidden: false, scrolledIntoView: 0, textContent: '',
        classList: {
            add(...xs) { xs.forEach(x => classSet.add(x)); },
            remove(...xs) { xs.forEach(x => classSet.delete(x)); },
            toggle(x, force) {
                if (force === undefined) {
                    if (classSet.has(x)) { classSet.delete(x); return false; }
                    classSet.add(x); return true;
                }
                if (force) classSet.add(x); else classSet.delete(x);
                return Boolean(force);
            },
            contains(x) { return classSet.has(x); },
        },
        setAttribute(k, v) { this.attrs[k] = String(v); },
        getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; },
        removeAttribute(k) { delete this.attrs[k]; },
        addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
        dispatch(type, event = {}) {
            event.currentTarget = this;
            event.target = event.target || this;
            for (const fn of listeners[type] || []) fn(event);
        },
        append(...items) {
            for (const item of items) {
                if (item && typeof item === 'object') item.parent = this;
                this.children.push(item);
            }
        },
        scrollIntoView() { this.scrolledIntoView++; },
        closest(selector) {
            let cur = this;
            while (cur) {
                if (selector === 'button[data-exp-filter]' && cur.tag === 'button' && cur.dataset.expFilter) return cur;
                if (selector === '.v2-fig-card' && cur.classList.contains('v2-fig-card')) return cur;
                if (selector === '.view-section' && cur.classList.contains('view-section')) return cur;
                cur = cur.parent;
            }
            return null;
        },
        querySelectorAll(sel) {
            const out = [];
            const visit = cur => {
                for (const c of cur.children || []) {
                    if (!c || typeof c !== 'object') continue;
                    const match =
                        (sel === 'button[data-exp-filter]' && c.tag === 'button' && c.dataset.expFilter) ||
                        (sel === '.v2-fig-card[data-exp-group]' && c.classList.contains('v2-fig-card') && c.dataset.expGroup);
                    if (match) out.push(c);
                    visit(c);
                }
            };
            visit(this);
            return out;
        },
    };
    return node;
}

const byIdMap = {};
const reg = n => { if (n.id) byIdMap[n.id] = n; return n; };

const modelsSec = reg(makeNode('section', {id: 'models', classes: ['view-section'], dataset: {view: 'models'}}));
const v2Exp = reg(makeNode('section', {id: 'v2Experiments', parent: modelsSec}));
modelsSec.append(v2Exp);

const filterGroup = reg(makeNode('div', {id: 'v2ExpFilterGroup', parent: v2Exp}));
v2Exp.append(filterGroup);
const btns = {};
for (const key of ['all', 'v1', 'v2', 'train']) {
    const b = makeNode('button', {attrs: {'aria-pressed': String(key === 'all')}, dataset: {expFilter: key}, parent: filterGroup});
    filterGroup.append(b);
    btns[key] = b;
}

const fig1 = reg(makeNode('article', {id: 'figPimaV1Selection', classes: ['v2-fig-card'], dataset: {expGroup: 'v1'}, parent: v2Exp}));
const fig2 = reg(makeNode('article', {id: 'figPimaV1RuleImpact', classes: ['v2-fig-card'], dataset: {expGroup: 'v1'}, parent: v2Exp}));
const fig3 = reg(makeNode('article', {id: 'figClevelandV2AB', classes: ['v2-fig-card'], dataset: {expGroup: 'v2'}, parent: v2Exp}));
const trainCard = reg(makeNode('article', {id: 'v2TrainDataSummary', classes: ['v2-fig-card'], dataset: {expGroup: 'train'}, parent: v2Exp}));
v2Exp.append(fig1, fig2, fig3, trainCard);

const windowObj = {
    location: {hash: ''},
    scrollTo() {},
    matchMedia() { return {matches: false}; },
    addEventListener() {},
};
const documentObj = {
    title: '',
    getElementById: id => byIdMap[id] || null,
    querySelector: () => null,
    querySelectorAll(sel) {
        if (sel === '.view-section') return [modelsSec];
        return [];
    },
    addEventListener() {},
};

const ctx = vm.createContext({window: windowObj, document: documentObj, Intl, setTimeout, clearTimeout});
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), ctx);

ctx.initV2ExperimentControls();

// Filter to V1 -> fig1 & fig2 visible, fig3 & trainCard hidden
filterGroup.dispatch('click', {target: btns.v1});
assert.equal(btns.v1.getAttribute('aria-pressed'), 'true');
assert.equal(btns.all.getAttribute('aria-pressed'), 'false');
assert.equal(fig1.hidden, false);
assert.equal(fig2.hidden, false);
assert.equal(fig3.hidden, true);
assert.equal(trainCard.hidden, true);

// Hash navigation to hidden #figClevelandV2AB automatically resets filter to 'all' and scrolls
windowObj.location.hash = '#figClevelandV2AB';
ctx.syncFromHash();
assert.equal(modelsSec.hidden, false);
assert.equal(fig3.hidden, false);
assert.equal(btns.all.getAttribute('aria-pressed'), 'true');
assert.equal(fig3.scrolledIntoView, 1);

// Filter to train -> only trainCard visible
filterGroup.dispatch('click', {target: btns.train});
assert.equal(fig1.hidden, true);
assert.equal(fig3.hidden, true);
assert.equal(trainCard.hidden, false);
"""
        result = subprocess.run(
            ["node", "-e", harness, str(WORKSPACE_JS)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
