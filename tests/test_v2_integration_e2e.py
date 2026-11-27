"""Day 3 end-to-end integration tests for V2-06 on temporary SQLite databases only."""

from contextlib import chdir, closing
import hashlib
from html.parser import HTMLParser
import importlib.util
import json
from math import isfinite
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from urllib.parse import unquote

import numpy as np

from medical_expert.data.loaders import Sample
from medical_expert.data.pipeline import fit_preprocessor
from medical_expert.ml.runtime import model_state, new_model
from medical_expert.web.appointments import DEMO_EXPERTS, DEMO_SLOTS
from medical_expert.web.diseases import DISEASES


ROOT = Path(__file__).resolve().parents[1]
REPO_HISTORY_DB = ROOT / "medical_history.db"
REAL_T06_RUN_DIR = ROOT / "results/t06-cv-seed42"
V2_MANIFEST_PATH = ROOT / "docs/v2/artifacts/v2_charts_manifest.json"
DOCS_V2_DIR = ROOT / "docs/v2"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
ISO_VN_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+07:00$")
BOOKING_CODE_RE = re.compile(r"^LH-[A-Z0-9]{8}$")

EXPECTED_KNOWLEDGE_SOURCES = (
    "https://archive.ics.uci.edu/dataset/45/heart+disease",
    "https://www.openml.org/d/37",
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC2245318/",
    "https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset",
    "https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease",
)

EXPECTED_SELECTED_VARIANTS = {
    "heart": "gaussian_nb",
    "diabetes": "knn",
    "liver": "logistic",
    "kidney": "tree",
}


class _DomNode:
    def __init__(self, tag, attrs, parent=None):
        self.tag = tag
        self.attrs = dict(attrs)
        self.parent = parent
        self.children = []
        self.text_parts = []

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
    VOID = {
        "area", "base", "br", "col", "embed", "hr", "img",
        "input", "link", "meta", "source", "track", "wbr",
    }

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


def _parse_html(markup):
    builder = _DomBuilder()
    builder.feed(markup)
    return builder.root


def _by_id(root, element_id):
    return next((n for n in root.walk() if n.attrs.get("id") == element_id), None)


def _find_all(root, predicate):
    return [n for n in root.walk() if predicate(n)]


def _file_fingerprint(path):
    if not path.exists():
        return None
    raw = path.read_bytes()
    return (len(raw), hashlib.sha256(raw).hexdigest())


def _build_fallback_models_run(target_dir):
    """Build a valid real NumPy models.json run only when gitignored results/t06-cv-seed42 is absent."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    def _fit_entry(features, samples_raw, variant):
        samples = [
            Sample(f"s{i}", dict(zip(features, row)), int(label))
            for i, (row, label) in enumerate(samples_raw)
        ]
        prep = fit_preprocessor(samples, features)
        X = prep.transform(samples)
        y = np.asarray([s.y for s in samples], dtype=int)
        est = new_model(variant).fit(X, y)
        return {
            "feature_order": list(features),
            "selected": variant,
            "preprocessor": {
                "medians": prep.medians.tolist(),
                "means": prep.means.tolist(),
                "scales": prep.scales.tolist(),
            },
            "models": {variant: model_state(variant, est)},
            "stats": [
                {
                    "name": variant,
                    "variant": variant,
                    "f1": 0.65,
                    "f1_std": 0.05,
                    "accuracy": 0.72,
                    "precision": 0.68,
                    "recall": 0.63,
                    "roc_auc": 0.75,
                }
            ],
            "tree_rules": "if x0 <= 0.00: class 0",
        }

    # Pima KNN (k=7): 1 positive + 6 negative points clustered around Case 5 (90, 26, 45) -> exact 1/7
    pima_rows = [
        ((90.0, 26.0, 45.0), 1),
        ((89.5, 25.9, 45.0), 0),
        ((90.5, 26.1, 45.0), 0),
        ((89.0, 26.2, 44.0), 0),
        ((91.0, 25.8, 46.0), 0),
        ((90.2, 26.3, 45.0), 0),
        ((89.8, 25.7, 45.0), 0),
        ((185.0, 36.0, 52.0), 1),
        ((175.0, 34.0, 48.0), 1),
        ((190.0, 38.0, 55.0), 1),
    ]
    cleveland_rows = [
        ((42.0, 118.0, 195.0), 0),
        ((46.0, 122.0, 205.0), 0),
        ((50.0, 125.0, 215.0), 0),
        ((52.0, 128.0, 220.0), 0),
        ((58.0, 138.0, 255.0), 1),
        ((62.0, 142.0, 268.0), 1),
        ((66.0, 150.0, 285.0), 1),
        ((70.0, 156.0, 300.0), 1),
    ]
    ilpd_rows = [
        ((0.7, 4.3, 32.0), 0),
        ((0.8, 4.1, 38.0), 0),
        ((0.9, 4.0, 40.0), 0),
        ((1.8, 3.3, 48.0), 1),
        ((2.5, 3.0, 55.0), 1),
        ((3.2, 2.8, 60.0), 1),
    ]
    ckd_rows = [
        ((0.8, 70.0, 30.0), 0),
        ((0.9, 75.0, 36.0), 0),
        ((1.0, 80.0, 40.0), 0),
        ((1.1, 80.0, 44.0), 0),
        ((2.4, 90.0, 56.0), 1),
        ((3.1, 100.0, 62.0), 1),
        ((4.2, 110.0, 68.0), 1),
        ((5.0, 120.0, 72.0), 1),
    ]

    payload = {
        "version": 1,
        "datasets": {
            "cleveland": _fit_entry(["age", "bp", "chol"], cleveland_rows, "gaussian_nb"),
            "pima": _fit_entry(["glucose", "bmi", "age"], pima_rows, "knn"),
            "ilpd": _fit_entry(["bilirubin", "albumin", "age"], ilpd_rows, "logistic"),
            "ckd": _fit_entry(["creatinine", "bp", "age"], ckd_rows, "tree"),
        },
    }
    (target_dir / "models.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target_dir


def _strip_fenced_code(markdown_text):
    out_lines = []
    in_fence = False
    fence_char = None
    fence_len = 0
    for line in markdown_text.splitlines():
        stripped = line.lstrip()
        if not in_fence:
            open_match = re.match(r"^(`{3,}|~{3,})", stripped)
            if open_match:
                in_fence = True
                fence_char = open_match.group(1)[0]
                fence_len = len(open_match.group(1))
                continue
            out_lines.append(line)
        else:
            close_match = re.match(rf"^{re.escape(fence_char)}{{{fence_len},}}\s*$", stripped)
            if close_match:
                in_fence = False
                fence_char = None
                fence_len = 0
    return "\n".join(out_lines)


def _github_heading_slug(heading_text):
    # Unwrap inline links/images and backticks before applying GitHub's slug rules.
    cleaned = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading_text)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned).strip().lower()
    cleaned = re.sub(r"[^\w\s-]", "", cleaned, flags=re.UNICODE)
    cleaned = re.sub(r"\s", "-", cleaned)
    return cleaned


def _extract_heading_slugs(md_path):
    slugs = set()
    counts = {}
    text = _strip_fenced_code(md_path.read_text(encoding="utf-8"))
    for line in text.splitlines():
        match = re.match(r"^#{1,6}\s+(.+?)\s*#*$", line)
        if not match:
            continue
        base = _github_heading_slug(match.group(1))
        idx = counts.get(base, 0)
        counts[base] = idx + 1
        slugs.add(base if idx == 0 else f"{base}-{idx}")
    return slugs


def _strip_inline_code_spans(text):
    # Remove inline code spans (`...`, ``...``) per line; link text like [`sym`](url) becomes [](url) so real links still validate.
    return re.sub(r"(`+)(?!`)([^\n]*?)(?<!`)\1(?!`)", "", text)


def _find_broken_markdown_links(md_files, root_dir):
    """Validate all local relative markdown links and image references in md_files."""
    link_pattern = re.compile(r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(([^)]*)\)")
    heading_cache = {}
    checked_links = 0
    broken = []
    root_resolved = Path(root_dir).resolve()

    for md_path in md_files:
        body = _strip_inline_code_spans(_strip_fenced_code(md_path.read_text(encoding="utf-8")))
        for match in link_pattern.finditer(body):
            raw_target = match.group(1).strip()
            if not raw_target:
                checked_links += 1
                broken.append(f"{md_path.name} -> empty target")
                continue
            # Strip optional markdown title: (path "title")
            if raw_target.startswith("<") and ">" in raw_target:
                target = raw_target[1 : raw_target.index(">")]
            else:
                target = raw_target.split()[0]

            if target.startswith(("http://", "https://", "mailto:")):
                continue

            checked_links += 1
            if "#" in target:
                rel_part, anchor = target.split("#", 1)
            else:
                rel_part, anchor = target, None

            rel_decoded = unquote(rel_part)
            resolved = (md_path.parent / rel_decoded).resolve() if rel_decoded else md_path.resolve()
            try:
                resolved.relative_to(root_resolved)
            except ValueError:
                broken.append(f"{md_path.name} -> {target} (escapes repo root)")
                continue

            if not resolved.is_file():
                broken.append(f"{md_path.name} -> {target} (missing file: {resolved})")
                continue

            if anchor and resolved.suffix.lower() == ".md":
                if resolved not in heading_cache:
                    heading_cache[resolved] = _extract_heading_slugs(resolved)
                anchor_decoded = unquote(anchor).lower()
                if anchor_decoded not in heading_cache[resolved]:
                    broken.append(
                        f"{md_path.name} -> {target} (missing heading anchor #{anchor})"
                    )

    return checked_links, broken


class V2Day3IntegrationE2ETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_db_before = _file_fingerprint(REPO_HISTORY_DB)
        cls.directory = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.startup_db = cls.directory / "startup.sqlite"

        if (REAL_T06_RUN_DIR / "models.json").is_file():
            cls.using_real_t06_models = True
            cls.model_run_dir = REAL_T06_RUN_DIR
        else:
            cls.using_real_t06_models = False
            cls.model_run_dir = _build_fallback_models_run(cls.directory / "fallback_run")

        spec = importlib.util.spec_from_file_location(
            "v2_day3_e2e_app", ROOT / "medical_expert/web/app.py"
        )
        cls.module = importlib.util.module_from_spec(spec)
        with chdir(cls.directory), patch.dict(
            os.environ,
            MEDICAL_HISTORY_DB=str(cls.startup_db),
            MEDICAL_MODEL_RUN=str(cls.model_run_dir),
            MEDICAL_V2_ARTIFACTS_DIR=str(ROOT / "docs/v2/artifacts"),
        ):
            spec.loader.exec_module(cls.module)

        cls.module.app.template_folder = str(ROOT / "medical_expert/web/templates")
        cls.module.app.static_folder = str(ROOT / "medical_expert/web/static")

    @classmethod
    def tearDownClass(cls):
        repo_db_after = _file_fingerprint(REPO_HISTORY_DB)
        if repo_db_after != cls.repo_db_before:
            raise AssertionError("medical_history.db in repo root was unexpectedly modified!")

    def setUp(self):
        self.enterContext(chdir(self.directory))
        db_dir = Path(self.enterContext(TemporaryDirectory()))
        self.db_path = db_dir / "day3_e2e.sqlite"
        self.enterContext(
            patch.dict(
                self.module.app.config,
                DATABASE=str(self.db_path),
                V2_ARTIFACTS_DIR=str(ROOT / "docs/v2/artifacts"),
            )
        )
        self.module.init_db()
        self.client = self.module.app.test_client()

    def _history_count(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            return conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]

    def test_root_page_serves_homepage_knowledge_experiments_and_experts_ui(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        doc = _parse_html(html)

        # Inline offline favicon avoids browser /favicon.ico 404 errors in console
        icon_links = _find_all(
            doc, lambda n: n.tag == "link" and n.attrs.get("rel") == "icon"
        )
        self.assertEqual(len(icon_links), 1)
        self.assertTrue(icon_links[0].attrs.get("href", "").startswith("data:image/svg+xml,"))

        # 1. Homepage CTAs & scope/demo disclaimers
        home = _by_id(doc, "home")
        self.assertIsNotNone(home)
        demo_btn = _by_id(doc, "homeDemoBtn")
        experts_btn = _by_id(doc, "homeExpertsBtn")
        self.assertIsNotNone(demo_btn)
        self.assertIsNotNone(experts_btn)
        self.assertIn("Xem ca minh họa", demo_btn.text())
        self.assertIn("Xem lịch chuyên gia", experts_btn.text())
        home_text = home.text()
        self.assertIn("Sản phẩm học tập", home_text)
        self.assertIn("Không phải tư vấn hay chẩn đoán y khoa lâm sàng", home_text)
        self.assertIn("dữ liệu demo", home_text.lower())

        # 2. Knowledge: 2 required sections, 5 external source URLs, Pima OGTT + unverified unit note
        knowledge = _by_id(doc, "knowledge")
        sec_meas = _by_id(doc, "knowledgeMeasurements")
        sec_interp = _by_id(doc, "knowledgeInterpretation")
        self.assertIsNotNone(knowledge)
        self.assertIsNotNone(sec_meas)
        self.assertIsNotNone(sec_interp)
        knowledge_hrefs = {
            node.attrs.get("href")
            for node in _find_all(knowledge, lambda n: n.tag == "a" and "href" in n.attrs)
        }
        for url in EXPECTED_KNOWLEDGE_SOURCES:
            self.assertIn(url, knowledge_hrefs)
        meas_text = sec_meas.text().lower()
        self.assertIn("ogtt", meas_text)
        self.assertIn("chưa được xác minh", meas_text)

        # 3. Experiments: 3 Matplotlib figure cards, source tables, and repro command
        manifest = json.loads(V2_MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest_by_anchor = {fig["anchor_id"]: fig for fig in manifest["figures"]}

        v2_exp = _by_id(doc, "v2Experiments")
        self.assertIsNotNone(v2_exp)
        for fig_id in ("figPimaV1Selection", "figPimaV1RuleImpact", "figClevelandV2AB"):
            card = _by_id(v2_exp, fig_id)
            self.assertIsNotNone(card, f"Missing figure card #{fig_id}")
            imgs = _find_all(card, lambda n: n.tag == "img")
            self.assertEqual(len(imgs), 1, f"Expected 1 chart <img> in #{fig_id}")
            fig_meta = manifest_by_anchor[fig_id]
            self.assertEqual(imgs[0].attrs.get("src"), fig_meta["image_url"])
            card_text = card.text()
            self.assertIn(fig_meta["source_csv"], card_text)
            self.assertIn(fig_meta["dataset_label"], card_text)
            self.assertIn(fig_meta["version"], card_text)
            self.assertIn(fig_meta["split"], card_text)

        expected_tables = (
            ("v2PimaCvTable", 6, ("K-Nearest Neighbors", "0.6655 ± 0.0644", "0.0000 ± 0.0000")),
            (
                "v2PimaHoldoutTable",
                3,
                ("30", "14", "-16", "19", "31", "+12", "24", "40", "81", "69", "0.495", "0.640"),
            ),
            (
                "v2ClevelandAbTable",
                5,
                ("0.5868 ± 0.0263", "0.6164 ± 0.0768", "-0.0836", "4W/1L/0T", "38 → 38", "49 → 44"),
            ),
            ("v2TrainLabelsTable", 4, ("131 / 242", "111 / 242", "400 / 614", "214 / 614")),
            ("v2TrainMissingTable", 7, ("4 / 614", "10 / 614")),
        )
        for table_id, expected_tbody_rows, expected_tokens in expected_tables:
            table = _by_id(v2_exp, table_id)
            self.assertIsNotNone(table, f"Missing source table #{table_id}")
            tbodies = _find_all(table, lambda n: n.tag == "tbody")
            self.assertEqual(len(tbodies), 1, f"Expected 1 <tbody> in #{table_id}")
            body_rows = [child for child in tbodies[0].children if child.tag == "tr"]
            self.assertEqual(len(body_rows), expected_tbody_rows, f"Row count mismatch in #{table_id}")
            table_text = table.text()
            for token in expected_tokens:
                self.assertIn(token, table_text, f"Missing '{token}' in #{table_id}")

        repro = _by_id(v2_exp, "v2ReproCmd")
        self.assertIsNotNone(repro)
        self.assertIn(manifest["reproduction_command"], repro.text())

        exp_api = self.client.get("/api/experiments/v2")
        self.assertEqual(exp_api.status_code, 200)
        exp_payload = exp_api.get_json()
        self.assertEqual(exp_payload["mode"], "full")
        self.assertEqual(
            [fig["id"] for fig in exp_payload["figures"]],
            ["pima_v1_model_selection", "pima_v1_rule_impact", "cleveland_v2_ab_folds"],
        )
        self.assertTrue(all(fig["status"] == "ready" for fig in exp_payload["figures"]))

        # 4. Experts booking UI controls & disclaimer
        experts = _by_id(doc, "experts")
        self.assertIsNotNone(experts)
        for elem_id in (
            "expertList",
            "expertSlotList",
            "bookingConfirmPanel",
            "confirmBookingBtn",
            "appointmentLookupForm",
            "lookupCodeInput",
        ):
            self.assertIsNotNone(_by_id(experts, elem_id), f"Missing booking element #{elem_id}")
        self.assertIn("Dữ liệu demo", experts.text())

    def test_all_three_matplotlib_pngs_serve_valid_png_matching_manifest_hashes(self):
        manifest = json.loads(V2_MANIFEST_PATH.read_text(encoding="utf-8"))
        figures = manifest["figures"]
        self.assertEqual(len(figures), 3)

        for fig in figures:
            with self.subTest(figure=fig["id"]):
                self.assertEqual(fig["status"], "ready")
                url = fig["image_url"]
                self.assertTrue(url.startswith("/static/charts/"))
                self.assertTrue(url.endswith(".png"))

                with self.client.get(url) as resp:
                    self.assertEqual(resp.status_code, 200)
                    self.assertTrue(
                        resp.content_type.startswith("image/png"),
                        f"Unexpected Content-Type for {url}: {resp.content_type}",
                    )
                    raw = resp.data
                self.assertTrue(raw.startswith(PNG_SIGNATURE), f"Invalid PNG header for {url}")
                self.assertGreaterEqual(len(raw), 24)
                width, height = struct.unpack(">II", raw[16:24])
                self.assertEqual((width, height), (fig["image_width"], fig["image_height"]))
                digest = hashlib.sha256(raw).hexdigest()
                self.assertEqual(digest, fig["image_sha256"])

    def test_all_four_diseases_model_stats_and_inference_traces_e2e(self):
        catalog_resp = self.client.get("/api/diseases")
        self.assertEqual(catalog_resp.status_code, 200)
        catalog = catalog_resp.get_json()
        self.assertEqual(set(catalog.keys()), {"heart", "diabetes", "liver", "kidney"})
        self.assertTrue(catalog["heart"]["has_target_rules"])
        self.assertTrue(catalog["diabetes"]["has_target_rules"])
        self.assertFalse(catalog["liver"]["has_target_rules"])
        self.assertFalse(catalog["kidney"]["has_target_rules"])

        for dkey, expected_variant in EXPECTED_SELECTED_VARIANTS.items():
            with self.subTest(model_stats=dkey):
                stats_resp = self.client.get(f"/api/model_stats/{dkey}")
                self.assertEqual(stats_resp.status_code, 200)
                body = stats_resp.get_json()
                self.assertEqual(body["selected_model"], expected_variant)
                self.assertTrue(body["selected_model_name"])
                self.assertEqual(body["evaluation"], "train_cv")
                self.assertIsInstance(body["stats"], list)
                self.assertGreaterEqual(len(body["stats"]), 1)
                self.assertIsInstance(body["tree_rules"], str)

        # 1. Pima Case 5: live continuous-fuzzy trace (ml=1/7, rule=0.05, combined=13/70)
        before = self._history_count()
        c5_resp = self.client.post(
            "/api/diagnose",
            json={"disease": "diabetes", "inputs": {"glucose": 90, "bmi": 26, "age": 45}},
        )
        self.assertEqual(c5_resp.status_code, 200)
        c5 = c5_resp.get_json()
        c5_trace = c5["trace"]
        expected_ml = 1.0 / 7.0
        expected_rule = 0.05
        expected_combined = expected_rule + expected_ml * (1.0 - expected_rule)
        self.assertEqual(c5_trace["target"], "pima")
        self.assertAlmostEqual(c5_trace["ml"]["score"], expected_ml, places=12)
        self.assertEqual(c5_trace["result"]["rule_status"], "matched")
        self.assertAlmostEqual(c5_trace["result"]["rule_score"], expected_rule, places=12)
        self.assertAlmostEqual(c5_trace["result"]["combined_score"], expected_combined, places=12)
        self.assertEqual(c5_trace["result"]["predicted_label"], 0)
        self.assertEqual(len(c5_trace["fired_rules"]), 1)
        c5_facts = {f["feature"]: f for f in c5_trace["facts"]}
        self.assertEqual(c5_facts["age"]["key"], "age_at_least_35")
        self.assertAlmostEqual(c5_facts["age"]["membership"], 1.0, places=12)
        self.assertEqual(c5_facts["bmi"]["key"], "bmi_elevated")
        self.assertAlmostEqual(c5_facts["bmi"]["membership"], 1.0 / 7.0, places=12)
        self.assertIsNone(c5_facts["glucose"]["key"])
        self.assertIsNone(c5_facts["glucose"]["unit"])
        pima_rule = c5_trace["fired_rules"][0]
        self.assertEqual(pima_rule["id"], "PIMA_TARGET_01")
        self.assertAlmostEqual(pima_rule["base_cf"], 0.35, places=12)
        self.assertAlmostEqual(pima_rule["degree"], 1.0 / 7.0, places=12)
        self.assertAlmostEqual(pima_rule["cf"], 0.05, places=12)
        self.assertTrue(pima_rule["used_in_fusion"])
        self.assertEqual(self._history_count(), before + 1)

        # 1b. Cleveland valid Case 1: target rule fuses (base_cf=0.35), secondary rule stays display-only
        c1_resp = self.client.post(
            "/api/diagnose",
            json={"disease": "heart", "inputs": {"age": 60, "bp": 135, "chol": 230}},
        )
        self.assertEqual(c1_resp.status_code, 200)
        c1_trace = c1_resp.get_json()["trace"]
        c1_rules = {r["id"]: r for r in c1_trace["fired_rules"]}
        self.assertEqual(set(c1_rules.keys()), {"CLEV_TARGET_01", "CLEV_SECONDARY_01"})
        self.assertTrue(c1_rules["CLEV_TARGET_01"]["used_in_fusion"])
        self.assertFalse(c1_rules["CLEV_SECONDARY_01"]["used_in_fusion"])
        self.assertAlmostEqual(c1_trace["result"]["rule_score"], 0.35, places=12)
        self.assertAlmostEqual(
            c1_trace["result"]["combined_score"],
            0.35 + c1_trace["ml"]["score"] * (1.0 - 0.35),
            places=12,
        )
        self.assertEqual(self._history_count(), before + 2)

        # 2. Cleveland missing-feature Case 2: ML uses train median; rule keeps chol unknown
        c2_resp = self.client.post(
            "/api/diagnose",
            json={"disease": "heart", "inputs": {"age": 60, "bp": 135, "chol": None}},
        )
        self.assertEqual(c2_resp.status_code, 200)
        c2 = c2_resp.get_json()
        c2_trace = c2["trace"]
        c2_ml = c2_trace["ml"]["score"]
        self.assertEqual(c2_trace["target"], "cleveland")
        self.assertTrue(isfinite(c2_ml))
        self.assertGreaterEqual(c2_ml, 0.0)
        self.assertLessEqual(c2_ml, 1.0)

        clev_model = self.module.MODELS["cleveland"]
        chol_idx = clev_model.feature_order.index("chol")
        train_median_chol = float(clev_model.preprocessor.medians[chol_idx])
        median_score = clev_model.score({"age": 60, "bp": 135, "chol": train_median_chol})
        self.assertAlmostEqual(c2_ml, median_score, places=12)
        if self.using_real_t06_models:
            self.assertAlmostEqual(train_median_chol, 243.0, places=9)
            self.assertAlmostEqual(c2_ml, 0.5542950816882605, places=9)

        chol_fact = next(f for f in c2_trace["facts"] if f["feature"] == "chol")
        self.assertEqual(chol_fact["key"], "chol_elevated")
        self.assertIsNone(chol_fact["value"])
        self.assertIsNone(chol_fact["membership"])
        self.assertIsNone(chol_fact["value_boolean"])
        self.assertEqual(c2_trace["fired_rules"], [])
        self.assertEqual(c2_trace["result"]["rule_status"], "no_matching_target_rule")
        self.assertIsNone(c2_trace["result"]["rule_score"])
        self.assertAlmostEqual(c2_trace["result"]["combined_score"], c2_ml, places=12)
        self.assertEqual(self._history_count(), before + 3)

        # 3. Out-of-range Case 6: HTTP 400 (inputs.chol) and does NOT increment history
        count_before_oob = self._history_count()
        c6_resp = self.client.post(
            "/api/diagnose",
            json={"disease": "heart", "inputs": {"age": 60, "bp": 135, "chol": 900}},
        )
        self.assertEqual(c6_resp.status_code, 400)
        c6_errors = c6_resp.get_json()["errors"]
        self.assertIn("inputs.chol", c6_errors)
        self.assertEqual(self._history_count(), count_before_oob)

        # 4. Liver (ilpd) & Kidney (ckd, bp=80): HTTP 200 with ML-only trace
        for dkey, expected_target, inputs in (
            ("liver", "ilpd", {"bilirubin": 1.0, "albumin": 4.0, "age": 45}),
            ("kidney", "ckd", {"creatinine": 1.2, "bp": 80, "age": 45}),
        ):
            with self.subTest(ml_only_disease=dkey):
                prev = self._history_count()
                resp = self.client.post("/api/diagnose", json={"disease": dkey, "inputs": inputs})
                self.assertEqual(resp.status_code, 200)
                trace = resp.get_json()["trace"]
                self.assertEqual(trace["target"], expected_target)
                self.assertFalse(catalog[dkey]["has_target_rules"])
                self.assertTrue(isfinite(trace["ml"]["score"]))
                self.assertGreaterEqual(trace["ml"]["score"], 0.0)
                self.assertLessEqual(trace["ml"]["score"], 1.0)
                self.assertEqual(trace["fired_rules"], [])
                self.assertEqual(trace["result"]["rule_status"], "no_matching_target_rule")
                self.assertIsNone(trace["result"]["rule_score"])
                self.assertAlmostEqual(
                    trace["result"]["combined_score"], trace["ml"]["score"], places=12
                )
                self.assertEqual(self._history_count(), prev + 1)

    def test_booking_flow_concurrent_race_and_fresh_subprocess_restart_persistence(self):
        # 1. Seed all 4 valid diagnoses + 1 rejected out-of-range diagnosis on this temp DB
        valid_cases = [
            ("diabetes", {"glucose": 90, "bmi": 26, "age": 45}),
            ("heart", {"age": 60, "bp": 135, "chol": None}),
            ("liver", {"bilirubin": 1.0, "albumin": 4.0, "age": 45}),
            ("kidney", {"creatinine": 1.2, "bp": 80, "age": 45}),
        ]
        expected_ml_probs = []
        for disease, inputs in valid_cases:
            res = self.client.post("/api/diagnose", json={"disease": disease, "inputs": inputs})
            self.assertEqual(res.status_code, 200)
            expected_ml_probs.append(res.get_json()["trace"]["ml"]["score"])

        oob = self.client.post(
            "/api/diagnose",
            json={"disease": "heart", "inputs": {"age": 60, "bp": 135, "chol": 900}},
        )
        self.assertEqual(oob.status_code, 400)
        self.assertEqual(self._history_count(), len(valid_cases))

        # 2. Experts catalog, Expert #5 empty slots, Expert #1 open slots, and contract error codes
        experts_resp = self.client.get("/api/experts")
        self.assertEqual(experts_resp.status_code, 200)
        experts = experts_resp.get_json()
        self.assertEqual(
            [(e["id"], e["name"], e["specialty"]) for e in experts],
            list(DEMO_EXPERTS),
        )

        missing_expert_slots = self.client.get("/api/experts/999/slots")
        self.assertEqual(missing_expert_slots.status_code, 404)
        self.assertEqual(self.client.post("/api/appointments", json={"slot_id": "bad"}).status_code, 400)
        self.assertEqual(self.client.post("/api/appointments", json={"slot_id": 999999}).status_code, 404)

        expert5_slots = self.client.get("/api/experts/5/slots")
        self.assertEqual(expert5_slots.status_code, 200)
        self.assertEqual(expert5_slots.get_json(), [])

        expert1_slots_resp = self.client.get("/api/experts/1/slots")
        self.assertEqual(expert1_slots_resp.status_code, 200)
        expert1_slots = expert1_slots_resp.get_json()
        self.assertGreaterEqual(len(expert1_slots), 2)
        for slot in expert1_slots:
            self.assertRegex(slot["starts_at"], ISO_VN_RE)

        # 3. True concurrent booking race on Expert #1's first slot -> {201, 409}
        target_slot = expert1_slots[0]
        barrier = threading.Barrier(2)
        outcomes = []
        thread_errors = []
        lock = threading.Lock()

        def racer():
            try:
                client = self.module.app.test_client()
                barrier.wait(timeout=5)
                response = client.post("/api/appointments", json={"slot_id": target_slot["id"]})
                with lock:
                    outcomes.append((response.status_code, response.get_json()))
            except BaseException as exc:
                with lock:
                    thread_errors.append(repr(exc))

        threads = [threading.Thread(target=racer) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive())

        self.assertEqual(thread_errors, [], f"Booking race thread error(s): {thread_errors}")
        statuses = sorted(status for status, _ in outcomes)
        self.assertEqual(statuses, [201, 409])

        booked = next(payload for status, payload in outcomes if status == 201)
        conflict = next(payload for status, payload in outcomes if status == 409)
        self.assertRegex(booked["code"], BOOKING_CODE_RE)
        self.assertEqual(booked["slot_id"], target_slot["id"])
        self.assertEqual(booked["expert_id"], 1)
        self.assertEqual(booked["starts_at"], target_slot["starts_at"])
        self.assertIn("slot_id", conflict["errors"])

        # Booked slot disappears from Expert #1 available slots; lookup by code succeeds
        remaining_slots = self.client.get("/api/experts/1/slots").get_json()
        self.assertEqual(len(remaining_slots), len(expert1_slots) - 1)
        self.assertNotIn(target_slot["id"], [s["id"] for s in remaining_slots])

        lookup_resp = self.client.get(f"/api/appointments/{booked['code']}")
        self.assertEqual(lookup_resp.status_code, 200)
        self.assertEqual(lookup_resp.get_json(), booked)

        # 4. Fresh subprocess Flask restart via root app.py on the exact same temp MEDICAL_HISTORY_DB
        restart_script = """
import json, sys
import app as root_app

client = root_app.app.test_client()
code = sys.argv[1]
slot_id = int(sys.argv[2])

home = client.get('/')
exp_api = client.get('/api/experiments/v2')
with client.get('/static/charts/v2_pima_v1_model_selection.png') as chart:
    chart_status = chart.status_code
    chart_ct = chart.content_type
lookup = client.get(f'/api/appointments/{code}')
lookup_lower = client.get(f'/api/appointments/{code.lower()}')
lookup_missing = client.get('/api/appointments/LH-00000000')
slots1 = client.get('/api/experts/1/slots')
slots5 = client.get('/api/experts/5/slots')
rebook = client.post('/api/appointments', json={'slot_id': slot_id})
history = client.get('/api/history')

print(json.dumps({
    'home_status': home.status_code,
    'home_has_experiments': 'id="v2Experiments"' in home.get_data(as_text=True),
    'exp_api_status': exp_api.status_code,
    'chart_status': chart_status,
    'chart_ct': chart_ct,
    'lookup_status': lookup.status_code,
    'lookup_body': lookup.get_json(),
    'lookup_lower_status': lookup_lower.status_code,
    'lookup_lower_body': lookup_lower.get_json(),
    'lookup_missing_status': lookup_missing.status_code,
    'slots1_status': slots1.status_code,
    'slots1_ids': [s['id'] for s in slots1.get_json()],
    'slots5_status': slots5.status_code,
    'slots5_body': slots5.get_json(),
    'rebook_status': rebook.status_code,
    'history_status': history.status_code,
    'history_rows': history.get_json(),
}))
"""
        env = dict(
            os.environ,
            MEDICAL_HISTORY_DB=str(self.db_path),
            MEDICAL_MODEL_RUN=str(self.model_run_dir),
            MEDICAL_V2_ARTIFACTS_DIR=str(ROOT / "docs/v2/artifacts"),
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", restart_script, booked["code"], str(target_slot["id"])],
            cwd=str(ROOT),
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        after = json.loads(proc.stdout)

        self.assertEqual(after["home_status"], 200)
        self.assertTrue(after["home_has_experiments"])
        self.assertEqual(after["exp_api_status"], 200)
        self.assertEqual(after["chart_status"], 200)
        self.assertTrue(after["chart_ct"].startswith("image/png"))
        self.assertEqual(after["lookup_status"], 200)
        self.assertEqual(after["lookup_body"], booked)
        self.assertEqual(after["lookup_lower_status"], 200)
        self.assertEqual(after["lookup_lower_body"], booked)
        self.assertEqual(after["lookup_missing_status"], 404)
        self.assertEqual(after["slots1_status"], 200)
        self.assertNotIn(target_slot["id"], after["slots1_ids"])
        self.assertEqual(len(after["slots1_ids"]), len(expert1_slots) - 1)
        self.assertEqual(after["slots5_status"], 200)
        self.assertEqual(after["slots5_body"], [])
        self.assertEqual(after["rebook_status"], 409)

        self.assertEqual(after["history_status"], 200)
        rows = after["history_rows"]
        self.assertEqual(len(rows), len(valid_cases))
        # /api/history orders newest first (timestamp DESC, id DESC)
        self.assertEqual([row[1] for row in rows], ["kidney", "liver", "heart", "diabetes"])
        for row, expected_prob in zip(rows, reversed(expected_ml_probs), strict=True):
            self.assertAlmostEqual(row[3], expected_prob, places=9)
        heart_row = next(row for row in rows if row[1] == "heart")
        self.assertIn("'chol': None", heart_row[2])
        self.assertFalse(any("900" in row[2] for row in rows))

        with closing(sqlite3.connect(self.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM slots").fetchone()[0], len(DEMO_SLOTS))
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0], 1)

    def test_docs_v2_markdown_local_links_resolve_and_demo_script_covers_key_facts(self):
        md_files = sorted(DOCS_V2_DIR.glob("*.md"))
        names = {path.name for path in md_files}
        for required in ("SPEC.md", "TASKS.md", "REVIEW.md", "STATUS.md", "DEMO_SCRIPT.md"):
            self.assertIn(required, names)

        checked_links, broken = _find_broken_markdown_links(md_files, ROOT)
        self.assertGreater(checked_links, 0)
        self.assertEqual(broken, [], "Broken local markdown links:\n" + "\n".join(broken))

        # Self-check: verify the link validator catches broken files, images, anchors, empty targets,
        # and nested-bracket labels while ignoring fenced/inline code and respecting GitHub slugs.
        with TemporaryDirectory() as tmp_docs_root:
            tmp_root = Path(tmp_docs_root)
            target_md = tmp_root / "target.md"
            target_md.write_text("# A · B\n\n## Thực nghiệm Cleveland\n", encoding="utf-8")
            sample_md = tmp_root / "sample.md"
            sample_md.write_text(
                "\n".join([
                    "[ok-anchor](target.md#a--b)",
                    "[ok-encoded](target.md#th%E1%BB%B1c-nghi%E1%BB%87m-cleveland)",
                    "[`code_label`](target.md)",
                    "`[ignored-inline-code](does_not_exist_inline.md)`",
                    "````markdown",
                    "```",
                    "[ignored-inside-4-tick-fence](does_not_exist.md)",
                    "```",
                    "````",
                    "[bad-empty]()",
                    "[bad-nested [23, 27]](missing_nested.md)",
                    "[bad-file](missing.md)",
                    "![bad-img](missing.png)",
                    "[bad-anchor](target.md#nonexistent-heading)",
                ]),
                encoding="utf-8",
            )
            sample_checked, sample_broken = _find_broken_markdown_links([sample_md], tmp_root)
            self.assertEqual(sample_checked, 8)
            self.assertEqual(len(sample_broken), 5)
            self.assertTrue(any("empty target" in item for item in sample_broken))
            self.assertTrue(any("missing_nested.md" in item for item in sample_broken))
            self.assertTrue(any("missing.md" in item for item in sample_broken))
            self.assertTrue(any("missing.png" in item for item in sample_broken))
            self.assertTrue(any("nonexistent-heading" in item for item in sample_broken))
            self.assertFalse(any("does_not_exist_inline.md" in item for item in sample_broken))

        # Sanity-check DEMO_SCRIPT.md core factual anchors & honest human checklist
        demo_text = (DOCS_V2_DIR / "DEMO_SCRIPT.md").read_text(encoding="utf-8")
        for expected_fragment in (
            "18,6%",
            "57,1%",
            "[23, 27]",
            "[25, 32]",
            "30 → 14",
            "19 → 31",
            "4W/1L/0T",
            "0,0836",
            "thalach",
            "201",
            "409",
            "--pima-cv-csv",
            "- [ ]",
        ):
            self.assertIn(expected_fragment, demo_text)


if __name__ == "__main__":
    unittest.main()
