"""Comprehensive tests for V2-07 guided Vietnamese assistant on temporary SQLite DBs."""

from contextlib import chdir, closing
import hashlib
from html.parser import HTMLParser
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from werkzeug.serving import WSGIRequestHandler, make_server

from tests.test_v2_integration_e2e import _build_fallback_models_run


class _QuietHandler(WSGIRequestHandler):
    def log(self, type, message, *args):
        return

    def log_message(self, format, *args):
        return


ROOT = Path(__file__).resolve().parents[1]
REPO_HISTORY_DB = ROOT / "medical_history.db"
REAL_T06_RUN_DIR = ROOT / "results/t06-cv-seed42"
WORKSPACE_JS = ROOT / "medical_expert/web/static/workspace.js"
ASSISTANT_JS = ROOT / "medical_expert/web/static/assistant.js"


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


class V2AssistantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_db_before = _file_fingerprint(REPO_HISTORY_DB)
        cls.directory = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.startup_db = cls.directory / "startup.sqlite"

        if (REAL_T06_RUN_DIR / "models.json").is_file():
            cls.using_real_t06 = True
            cls.model_run_dir = REAL_T06_RUN_DIR
        else:
            cls.using_real_t06 = False
            cls.model_run_dir = _build_fallback_models_run(cls.directory / "fallback_run")

        spec = importlib.util.spec_from_file_location(
            "v2_assistant_test_app", ROOT / "medical_expert/web/app.py"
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
        self.db_path = db_dir / "assistant_test.sqlite"
        self.enterContext(
            patch.dict(
                self.module.app.config,
                DATABASE=str(self.db_path),
                V2_ARTIFACTS_DIR=str(ROOT / "docs/v2/artifacts"),
            )
        )
        self.module.init_db()
        self.client = self.module.app.test_client()

    def _count_table(self, table_name):
        with closing(sqlite3.connect(self.db_path)) as conn:
            return conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]

    def _start_live_server(self):
        server = make_server(
            "127.0.0.1", 0, self.module.app, threaded=True, request_handler=_QuietHandler
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.shutdown(), thread.join(timeout=5), server.server_close()))
        return f"http://127.0.0.1:{server.server_port}"

    def test_assistant_html_structure_navigation_entries_accessibility_and_offline_assets(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        dom = _parse_html(resp.get_data(as_text=True))

        # Offline-ready: all scripts/links are local or inline data URIs
        for tag, attr in (("script", "src"), ("link", "href")):
            for node in _find_all(dom, lambda n, t=tag, a=attr: n.tag == t and a in n.attrs):
                self.assertFalse(
                    node.attrs[attr].startswith(("http://", "https://", "//")),
                    f"Unexpected external asset {tag}[{attr}]={node.attrs[attr]}",
                )

        # assistant.js is loaded after workspace.js and serves cleanly
        script_srcs = [
            n.attrs.get("src", "")
            for n in _find_all(dom, lambda n: n.tag == "script" and "src" in n.attrs)
        ]
        ws_idx = next(i for i, src in enumerate(script_srcs) if src.endswith("/workspace.js"))
        asst_idx = next(i for i, src in enumerate(script_srcs) if src.endswith("/assistant.js"))
        self.assertLess(ws_idx, asst_idx)
        with self.client.get("/static/assistant.js") as js_resp:
            self.assertEqual(js_resp.status_code, 200)
            self.assertIn("MedicalAssistant", js_resp.get_data(as_text=True))

        # Reachable from header nav and Homepage quick entry
        nav = next((n for n in dom.walk() if n.tag == "nav" and "view-nav" in n.classes), None)
        self.assertIsNotNone(nav)
        nav_asst = next(
            (a for a in _find_all(nav, lambda n: n.tag == "a") if a.attrs.get("data-view-link") == "assistant"),
            None,
        )
        self.assertIsNotNone(nav_asst)
        self.assertEqual(nav_asst.attrs.get("href"), "#assistant")
        self.assertIn("Trợ lý", nav_asst.text())

        home_btn = _by_id(_by_id(dom, "home"), "homeAssistantBtn")
        self.assertIsNotNone(home_btn)
        self.assertEqual(home_btn.attrs.get("href"), "#assistant")
        self.assertEqual(home_btn.attrs.get("data-view-link"), "assistant")

        # Assistant section starts hidden, declares educational/demo scope & accessible controls
        sec = _by_id(dom, "assistant")
        self.assertIsNotNone(sec)
        self.assertIn("hidden", sec.attrs)
        self.assertEqual(sec.attrs.get("data-view"), "assistant")

        sec_text = sec.text().lower()
        for phrase in (
            "sản phẩm học tập",
            "không thay thế bác sĩ",
            "dữ liệu lịch demo",
            "không gọi api ngoài",
            "không tư vấn kê đơn",
        ):
            self.assertIn(phrase, sec_text, f"Missing disclaimer phrase: {phrase}")

        log_el = _by_id(sec, "assistantMessages")
        self.assertIsNotNone(log_el)
        self.assertEqual(log_el.attrs.get("role"), "log")
        self.assertEqual(log_el.attrs.get("aria-live"), "polite")

        input_el = _by_id(sec, "assistantInput")
        self.assertIsNotNone(input_el)
        self.assertEqual(input_el.attrs.get("aria-describedby"), "assistantInputHint")
        label_el = next(
            (n for n in _find_all(sec, lambda n: n.tag == "label") if n.attrs.get("for") == "assistantInput"),
            None,
        )
        self.assertIsNotNone(label_el)

        for required_id in (
            "assistantTitle",
            "assistantModeBadge",
            "assistantResetBtn",
            "assistantQuickReplies",
            "assistantForm",
            "assistantSendBtn",
            "assistantContextSummary",
            "assistantStartDxBtn",
            "assistantStartBookBtn",
            "assistantStartLookupBtn",
        ):
            self.assertIsNotNone(_by_id(sec, required_id), f"Missing #{required_id}")

        # Sidebar links point to the two sourced knowledge sections
        asst_hrefs = {a.attrs.get("href") for a in _find_all(sec, lambda n: n.tag == "a")}
        self.assertIn("#knowledgeMeasurements", asst_hrefs)
        self.assertIn("#knowledgeInterpretation", asst_hrefs)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_assistant_end_to_end_flows_against_live_flask_and_temp_sqlite(self):
        base_url = self._start_live_server()

        # Pre-compute reference direct API traces for exact byte/value comparison
        direct_c5 = self.client.post(
            "/api/diagnose",
            json={"disease": "diabetes", "inputs": {"glucose": 90, "bmi": 26, "age": 45}},
        )
        self.assertEqual(direct_c5.status_code, 200)
        direct_c5_trace = direct_c5.get_json()["trace"]

        direct_missing = self.client.post(
            "/api/diagnose",
            json={"disease": "heart", "inputs": {"age": 60, "bp": 135, "chol": None}},
        )
        self.assertEqual(direct_missing.status_code, 200)
        direct_missing_trace = direct_missing.get_json()["trace"]

        direct_kidney = self.client.post(
            "/api/diagnose",
            json={"disease": "kidney", "inputs": {"creatinine": 1.2, "bp": 80, "age": 45}},
        )
        self.assertEqual(direct_kidney.status_code, 200)
        direct_kidney_trace = direct_kidney.get_json()["trace"]

        # Reset history cleanly before running the assistant walkthrough so counts start at 0
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("DELETE FROM history")
            conn.execute("DELETE FROM appointments")
        self.assertEqual(self._count_table("history"), 0)
        self.assertEqual(self._count_table("appointments"), 0)

        harness = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const [wsPath, asstPath, baseUrl] = process.argv.slice(1);
const refs = JSON.parse(fs.readFileSync(0, 'utf8'));

function makeNode(tag, {id = '', classes = [], attrs = {}, dataset = {}, parent = null} = {}) {
    const classSet = new Set(classes);
    const listeners = {};
    const node = {
        tag, id, attrs: {...attrs}, dataset: {...dataset}, parent, children: [],
        hidden: false, open: false, inert: false, disabled: false, value: '', placeholder: '',
        textContent: '', focused: 0, submitted: 0, scrollTop: 0, scrollHeight: 400,
        validity: {badInput: false},
        style: {vars: {}, setProperty(k, v) { this.vars[k] = v; }},
        get className() { return [...classSet].join(' '); },
        set className(val) {
            classSet.clear();
            for (const tok of String(val || '').split(/\s+/).filter(Boolean)) classSet.add(tok);
        },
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
        hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); },
        addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
        dispatch(type, event = {}) {
            event.currentTarget = this;
            event.target = event.target || this;
            event.preventDefault = event.preventDefault || (() => { event.defaultPrevented = true; });
            for (const fn of listeners[type] || []) fn(event);
        },
        focus() { this.focused++; },
        requestSubmit() { this.submitted++; },
        append(...items) {
            for (const item of items) {
                if (item && typeof item === 'object') item.parent = this;
                this.children.push(item);
            }
        },
        replaceChildren(...items) {
            this.children = [];
            this.append(...items);
        },
        scrollIntoView() { this.scrolledIntoView = (this.scrolledIntoView || 0) + 1; },
        closest(selector) {
            let cur = this;
            while (cur) {
                if (selector === '.view-nav' && cur.classList.contains('view-nav')) return cur;
                if (selector === '.view-section' && cur.classList.contains('view-section')) return cur;
                if (selector === '.field' && cur.classList.contains('field')) return cur;
                if (selector === '.v2-fig-card' && cur.classList.contains('v2-fig-card')) return cur;
                cur = cur.parent;
            }
            return null;
        },
        querySelector(sel) { return this.querySelectorAll(sel)[0] || null; },
        querySelectorAll(sel) {
            const out = [];
            const visit = cur => {
                for (const child of cur.children || []) {
                    if (!child || typeof child !== 'object') continue;
                    const match =
                        (sel === '.flow' && child.classList.contains('flow')) ||
                        (sel === '.metric-slider' && child.classList.contains('metric-slider')) ||
                        (sel === '.missing-toggle' && child.classList.contains('missing-toggle')) ||
                        (sel === 'button[type=submit]' && child.tag === 'button' && child.type === 'submit') ||
                        (sel === 'input[type="number"]' && child.tag === 'input' && child.type === 'number') ||
                        (sel === 'h2, h3, h4' && ['h2', 'h3', 'h4'].includes(child.tag));
                    if (match) out.push(child);
                    visit(child);
                }
            };
            visit(this);
            return out;
        },
    };
    return node;
}

function textOf(node) {
    if (!node) return '';
    if (typeof node === 'string') return node;
    return [node.textContent, ...(node.children || []).map(textOf)].filter(Boolean).join(' ');
}

function findAllNodes(node, pred, out = []) {
    if (!node || typeof node === 'string') return out;
    if (pred(node)) out.push(node);
    for (const c of node.children || []) findAllNodes(c, pred, out);
    return out;
}

const byIdMap = {};
const reg = node => { if (node.id) byIdMap[node.id] = node; return node; };

const viewNav = reg(makeNode('nav', {classes: ['view-nav']}));
const navLinks = {};
for (const view of ['home', 'knowledge', 'workspace', 'models', 'experts', 'assistant', 'history']) {
    const a = makeNode('a', {attrs: {href: '#' + view}, dataset: {viewLink: view}, parent: viewNav});
    viewNav.append(a);
    navLinks[view] = a;
}
const homeAssistantBtn = reg(makeNode('a', {id: 'homeAssistantBtn', attrs: {href: '#assistant'}, dataset: {viewLink: 'assistant'}}));

const sections = {};
for (const [view, titleId] of [
    ['home', 'homeTitle'], ['knowledge', 'knowledgeTitle'], ['workspace', 'workspaceTitle'],
    ['models', 'modelsTitle'], ['experts', 'expertsTitle'], ['assistant', 'assistantTitle'],
    ['history', 'historyTitle'],
]) {
    sections[view] = reg(makeNode('section', {id: view, classes: ['view-section'], dataset: {view}}));
    reg(makeNode('h2', {id: titleId, parent: sections[view]}));
}
const knowledgeMeasurements = reg(makeNode('section', {id: 'knowledgeMeasurements', parent: sections.knowledge}));
const knowledgeInterpretation = reg(makeNode('section', {id: 'knowledgeInterpretation', parent: sections.knowledge}));
knowledgeMeasurements.append(makeNode('h3', {id: 'knowledgeMeasurementsTitle', parent: knowledgeMeasurements}));
knowledgeInterpretation.append(makeNode('h3', {id: 'knowledgeInterpretationTitle', parent: knowledgeInterpretation}));
sections.knowledge.append(knowledgeMeasurements, knowledgeInterpretation);

for (const id of [
    'skipToMain', 'mainContent', 'viewAllToggle', 'activeModelPill', 'themeToggle', 'datasetContext',
    'diseaseTabs', 'presetList', 'activePresetName', 'groupName', 'outputDataset', 'modelDataset',
    'inputInfoDataset', 'techDetails', 'emptyState', 'waitNodeInputs', 'waitNodeModel',
    'waitNodeRules', 'waitRulePreview', 'waitInputChips', 'loading', 'resultSection', 'staleNotice',
    'traceInputs', 'traceFacts', 'traceRules', 'traceResult', 'livePipeline', 'fusionDetails',
    'outputTitle', 'diagnosisErrors', 'toastNotice', 'formErrorAnnouncer', 'modelStatus',
    'modelTable', 'modelChart', 'treeSection', 'treeRules', 'treeCards', 'activeModelBrief',
    'modelCountBadge', 'historyBody', 'historyCountBadge', 'expertsStatus', 'expertList',
    'selectedExpertMeta', 'expertSlotList', 'bookingConflictNotice', 'bookingReviewBox',
    'reviewExpertName', 'reviewExpertSpecialty', 'reviewSlotTime', 'reviewSlotIso',
    'confirmBookingBtn', 'cancelBookingBtn', 'bookingResultPanel', 'refreshExpertsBtn',
    'appointmentLookupForm', 'lookupCodeInput', 'lookupSubmitBtn', 'lookupCodeError',
    'appointmentLookupResult',
    'assistantModeBadge', 'assistantResetBtn', 'assistantMessages', 'assistantQuickReplies',
    'assistantForm', 'assistantInputHint', 'assistantInput', 'assistantSendBtn',
    'assistantContextSummary', 'assistantStartDxBtn', 'assistantStartBookBtn', 'assistantStartLookupBtn',
]) {
    reg(makeNode('div', {id}));
}
byIdMap.modelTable.tBodies = [{rows: [], replaceChildren() {}}];
byIdMap.modelTable.tHead = {rows: [{cells: []}], querySelector() { return null; }, addEventListener() {}};
byIdMap.emptyState.append(makeNode('div', {classes: ['flow']}));
byIdMap.bookingReviewBox.hidden = true;
byIdMap.bookingConflictNotice.hidden = true;
byIdMap.lookupCodeError.hidden = true;

const diagnosisForm = reg(makeNode('form', {id: 'diagnosisForm'}));
diagnosisForm.elements = {
    namedItem(name) {
        const visit = cur => {
            for (const c of cur.children || []) {
                if (c && typeof c === 'object') {
                    if (c.name === name) return c;
                    const hit = visit(c);
                    if (hit) return hit;
                }
            }
            return null;
        };
        return visit(diagnosisForm);
    },
};

const windowObj = {
    location: {hash: ''},
    history: {
        pushState(_, __, u) { windowObj.location.hash = u; },
        replaceState(_, __, u) { windowObj.location.hash = u; },
    },
    scrollTo() {},
    matchMedia() { return {matches: false}; },
    addEventListener() {},
};
const documentObj = {
    title: '',
    getElementById: id => byIdMap[id] || null,
    createElement: tag => makeNode(tag),
    createElementNS: (_, tag) => makeNode(tag),
    querySelector: () => null,
    querySelectorAll(sel) {
        if (sel === '.view-section') return Object.values(sections);
        if (sel === '[data-view-link]') return [...Object.values(navLinks), homeAssistantBtn];
        return [];
    },
    addEventListener() {},
};

const apiLog = [];
async function realFetch(url, options) {
    apiLog.push({url, method: options?.method || 'GET', body: options?.body || null});
    return fetch(baseUrl + url, options);
}

const context = vm.createContext({
    window: windowObj,
    document: documentObj,
    fetch: realFetch,
    setTimeout,
    clearTimeout,
    Intl,
    URL,
});
vm.runInContext(fs.readFileSync(wsPath, 'utf8'), context);
vm.runInContext(fs.readFileSync(asstPath, 'utf8'), context);

const lastBotMsg = () => {
    const bots = byIdMap.assistantMessages.children.filter(c => c.classList.contains('is-bot'));
    return bots[bots.length - 1];
};

(async () => {
    await context.start();
    const asst = context.MedicalAssistant;
    assert.ok(asst);
    assert.equal(asst.getState().initialized, true);

    // Navigate from Homepage entry into #assistant
    homeAssistantBtn.dispatch('click');
    assert.equal(sections.assistant.hidden, false);
    assert.equal(sections.home.hidden, true);
    assert.equal(windowObj.location.hash, '#assistant');
    assert.equal(navLinks.assistant.getAttribute('aria-current'), 'page');

    // === 1. Luồng 1: Pima Case 5 (glucose=90, bmi=26, age=45) -> exact identical trace ===
    await asst.triggerAction('start_dx', undefined, 'Nhập chỉ số & Suy luận');
    assert.equal(asst.getState().mode, 'dx_choose_disease');

    await asst.submitText('Tiểu đường');
    assert.equal(asst.getState().mode, 'dx_collect_field');
    assert.equal(asst.getState().dx.diseaseKey, 'diabetes');
    // Prompt mentions Pima 2h OGTT & unverified unit
    assert.match(textOf(lastBotMsg()), /OGTT/i);
    assert.match(textOf(lastBotMsg()), /chưa được xác minh/i);

    await asst.submitText('90');
    await asst.submitText('26');
    await asst.submitText('45');
    assert.equal(asst.getState().mode, 'dx_review');

    const dxPostsBefore = apiLog.filter(c => c.url === '/api/diagnose').length;
    await asst.triggerAction('dx_submit', undefined, 'Chạy suy luận');
    assert.equal(apiLog.filter(c => c.url === '/api/diagnose').length, dxPostsBefore + 1);
    assert.equal(asst.getState().mode, 'dx_done');

    const c5Trace = asst.getState().dx.lastTrace;
    assert.deepEqual(c5Trace, refs.c5Trace, 'Assistant Pima Case 5 trace MUST match direct API trace identically');

    const c5MsgText = textOf(lastBotMsg());
    assert.match(c5MsgText, /14,3%/);
    assert.match(c5MsgText, /5,0%/);
    assert.match(c5MsgText, /18,6%/);
    assert.match(c5MsgText, /PIMA_TARGET_01/);

    // Clicking "Xem chi tiết đầy đủ trong Suy luận" switches to #workspace without duplicate POST
    const openWsBtn = findAllNodes(lastBotMsg(), n => n.tag === 'button' && n.textContent.includes('Xem chi tiết đầy đủ'))[0];
    assert.ok(openWsBtn);
    const postsBeforeOpenWs = apiLog.filter(c => c.url === '/api/diagnose').length;
    openWsBtn.dispatch('click');
    assert.equal(sections.workspace.hidden, false);
    assert.equal(diagnosisForm.elements.namedItem('inputs.glucose').value, '90');
    assert.equal(diagnosisForm.elements.namedItem('inputs.bmi').value, '26');
    assert.equal(diagnosisForm.elements.namedItem('inputs.age').value, '45');
    assert.equal(byIdMap.resultSection.hidden, false);
    assert.equal(apiLog.filter(c => c.url === '/api/diagnose').length, postsBeforeOpenWs);

    // Return to #assistant
    navLinks.assistant.dispatch('click');
    assert.equal(sections.assistant.hidden, false);

    // === 2. Luồng 1: Invalid inputs (non-numeric, float age, out-of-range chol=900), edit field, and "Chưa biết" (null) ===
    await asst.triggerAction('start_dx', undefined, 'Suy luận nhóm bệnh khác');
    await asst.submitText('Tim mạch');
    assert.equal(asst.getState().dx.diseaseKey, 'heart');

    const postsBeforeInvalid = apiLog.filter(c => c.url === '/api/diagnose').length;
    // Non-numeric age
    await asst.submitText('abc');
    assert.equal(asst.getState().dx.fieldIndex, 0);
    assert.match(textOf(lastBotMsg()), /chưa phải là số nguyên/i);
    // Non-integer age
    await asst.submitText('45.5');
    assert.equal(asst.getState().dx.fieldIndex, 0);
    assert.match(textOf(lastBotMsg()), /số nguyên/i);
    // Valid age (enter 58 first, then we will edit to 60!)
    await asst.submitText('58');
    assert.equal(asst.getState().dx.fieldIndex, 1);

    // Valid bp
    await asst.submitText('135');
    assert.equal(asst.getState().dx.fieldIndex, 2);

    // Out-of-range chol = 900 -> rejected without advancing or calling /api/diagnose
    await asst.submitText('900');
    assert.equal(asst.getState().dx.fieldIndex, 2);
    assert.match(textOf(lastBotMsg()), /ngoài miền hợp lệ/i);
    assert.match(textOf(lastBotMsg()), /150 – 400 mg\/dL/);
    assert.equal(apiLog.filter(c => c.url === '/api/diagnose').length, postsBeforeInvalid);

    // Choose "Chưa biết" for chol
    await asst.submitText('chưa biết');
    assert.equal(asst.getState().mode, 'dx_review');
    assert.equal(asst.getState().dx.values.chol, null);
    assert.equal(asst.getState().dx.values.age, 58);

    await asst.submitText('sửa tuổi 99.5');
    assert.equal(asst.getState().mode, 'dx_edit_field');
    assert.equal(asst.getState().dx.values.age, 58);
    assert.ok(!byIdMap.assistantQuickReplies.children.some(btn => btn.dataset.assistantAction === 'dx_submit'));
    await asst.triggerAction('dx_submit');
    assert.equal(apiLog.filter(c => c.url === '/api/diagnose').length, postsBeforeInvalid);

    // Edit age from 58 -> 60 before submitting (also test invalid edit rejected cleanly)
    await asst.submitText('sửa tuổi');
    assert.equal(asst.getState().mode, 'dx_edit_field');
    assert.equal(asst.getState().dx.editingFieldKey, 'age');
    await asst.submitText('60.5');
    assert.equal(asst.getState().mode, 'dx_edit_field');
    await asst.submitText('60');
    assert.equal(asst.getState().mode, 'dx_review');
    assert.equal(asst.getState().dx.values.age, 60);
    assert.equal(asst.getState().dx.values.chol, null);

    // Submit Cleveland missing-chol case
    await asst.submitText('chạy suy luận');
    assert.equal(asst.getState().mode, 'dx_done');
    const missingTrace = asst.getState().dx.lastTrace;
    assert.deepEqual(missingTrace, refs.missingTrace, 'Assistant missing-chol trace MUST match direct API trace identically');
    const missingMsgText = textOf(lastBotMsg());
    assert.match(missingMsgText, /no_matching_target_rule/);
    assert.match(missingMsgText, /trung vị học từ tập train/i);
    assert.match(missingMsgText, /Chưa biết/);

    // === 2b. Luồng 1: ML-only disease (Thận / ckd) ===
    await asst.triggerAction('start_dx', undefined, 'Suy luận nhóm bệnh khác');
    await asst.submitText('Thận');
    await asst.submitText('1,2'); // Vietnamese comma decimal!
    await asst.submitText('80');
    await asst.submitText('45');
    await asst.triggerAction('dx_submit', undefined, 'Chạy suy luận');
    assert.deepEqual(asst.getState().dx.lastTrace, refs.kidneyTrace);
    assert.match(textOf(lastBotMsg()), /chỉ chạy mô hình ML/i);

    // === 3. Luồng 2: Booking flow (Expert #5 empty, Đổi ý = 0 POSTs, Confirm = 201, Lookup, External steal -> 409 reload -> re-pick & Confirm) ===
    // Pre-select Expert #1 in #experts view so we verify live slot sync across views!
    await context.loadExperts();
    await context.selectExpert(1);
    const initialExpert1SlotsCount = byIdMap.expertSlotList.children.length;
    assert.ok(initialExpert1SlotsCount >= 4);

    await asst.triggerAction('start_booking', undefined, 'Đặt lịch chuyên gia mẫu');
    assert.equal(asst.getState().mode, 'book_choose_expert');
    assert.equal(asst.getState().booking.expertsCount, 5);

    // Expert #5 (0 slots) handled gracefully
    await asst.triggerAction('book_pick_expert', 5, 'TS. BS. Đặng Thảo Vy');
    assert.match(textOf(lastBotMsg()), /không còn khung giờ trống/i);
    assert.equal(asst.getState().mode, 'book_choose_expert');

    // Pick Expert #1 -> 4 slots in UTC+7
    await asst.triggerAction('book_pick_expert', 1, 'BS. Nguyễn Minh Khang');
    assert.equal(asst.getState().mode, 'book_choose_slot');
    const slotList1 = asst.getState().booking.slots;
    assert.equal(slotList1.length, initialExpert1SlotsCount);
    assert.match(textOf(lastBotMsg()), /UTC\+7/);

    // Pick first slot -> confirmation step, 0 POST /api/appointments so far
    await asst.triggerAction('book_pick_slot', slotList1[0].id, 'Khung giờ 1');
    assert.equal(asst.getState().mode, 'book_confirm');
    assert.equal(apiLog.filter(c => c.url === '/api/appointments' && c.method === 'POST').length, 0);

    // Change mind ("Đổi ý / Hủy") -> 0 POSTs!
    await asst.triggerAction('book_confirm_no', undefined, 'Đổi ý / Hủy');
    assert.equal(apiLog.filter(c => c.url === '/api/appointments' && c.method === 'POST').length, 0);
    assert.match(textOf(lastBotMsg()), /chưa có lịch hẹn nào được tạo/i);

    // Also test typing "không đặt lịch" at confirmation -> STILL 0 POSTs!
    await asst.triggerAction('book_pick_expert', 1, 'Xem lại giờ trống');
    await asst.triggerAction('book_pick_slot', slotList1[0].id, 'Khung giờ 1');
    assert.equal(asst.getState().mode, 'book_confirm');
    await asst.submitText('không đặt lịch');
    assert.equal(apiLog.filter(c => c.url === '/api/appointments' && c.method === 'POST').length, 0);

    // Re-pick slot1 & Confirm -> 201, code LH-..., #experts synced!
    await asst.triggerAction('book_pick_expert', 1, 'Xem lại giờ trống');
    await asst.triggerAction('book_pick_slot', slotList1[0].id, 'Khung giờ 1');
    await asst.triggerAction('book_confirm_yes', undefined, 'Xác nhận đặt lịch');
    assert.equal(asst.getState().mode, 'book_done');
    const appt1 = asst.getState().booking.lastAppointment;
    assert.ok(appt1 && /^LH-[A-Z0-9]{8}$/.test(appt1.code));
    assert.equal(apiLog.filter(c => c.url === '/api/appointments' && c.method === 'POST').length, 1);
    // Verify #experts slot view dropped by 1 immediately
    assert.equal(byIdMap.expertSlotList.children.length, initialExpert1SlotsCount - 1);

    // Lookup booked code & unknown code & blocked dot-segment
    await asst.submitText(appt1.code);
    assert.match(textOf(lastBotMsg()), new RegExp(appt1.code));
    await asst.triggerAction('start_lookup', undefined, 'Tra cứu mã hẹn');
    await asst.submitText('LH-00000000');
    assert.match(textOf(lastBotMsg()), /Không tìm thấy/i);
    const lookupBeforeDot = apiLog.filter(c => c.url.startsWith('/api/appointments/')).length;
    await asst.submitText('..');
    assert.equal(apiLog.filter(c => c.url.startsWith('/api/appointments/')).length, lookupBeforeDot);

    // === 4. External steal triggers 409 -> assistant reloads remaining slots -> user re-picks & confirms ===
    await asst.triggerAction('start_booking', undefined, 'Đặt lịch chuyên gia mẫu');
    await asst.triggerAction('book_pick_expert', 1, 'BS. Nguyễn Minh Khang');
    const slotsBefore409 = asst.getState().booking.slots;
    assert.equal(slotsBefore409.length, initialExpert1SlotsCount - 1);
    const contestedSlot = slotsBefore409[0];

    // User selects contestedSlot and pauses at confirmation
    await asst.triggerAction('book_pick_slot', contestedSlot.id, 'Giờ sắp bị lấy');
    assert.equal(asst.getState().mode, 'book_confirm');

    // External client steals contestedSlot directly via Flask HTTP API (not through assistant)
    const stealRes = await fetch(baseUrl + '/api/appointments', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({slot_id: contestedSlot.id}),
    });
    assert.equal(stealRes.status, 201);

    // Now user confirms contestedSlot in assistant -> hits 409, auto-reloads remaining slots!
    await asst.triggerAction('book_confirm_yes', undefined, 'Xác nhận đặt lịch');
    assert.equal(asst.getState().mode, 'book_choose_slot');
    assert.match(textOf(lastBotMsg()), /409/);
    assert.match(textOf(lastBotMsg()), /vừa có người khác đặt/i);
    const remainingAfter409 = asst.getState().booking.slots;
    assert.equal(remainingAfter409.length, initialExpert1SlotsCount - 2);
    assert.ok(!remainingAfter409.some(s => s.id === contestedSlot.id));
    // #experts view also synced after 409
    assert.equal(byIdMap.expertSlotList.children.length, initialExpert1SlotsCount - 2);

    // User picks another remaining slot & confirms -> 201!
    const recoverySlot = remainingAfter409[0];
    await asst.triggerAction('book_pick_slot', recoverySlot.id, 'Chọn giờ mới');
    assert.equal(asst.getState().mode, 'book_confirm');
    await asst.triggerAction('book_confirm_yes', undefined, 'Xác nhận đặt lịch');
    assert.equal(asst.getState().mode, 'book_done');
    const appt2 = asst.getState().booking.lastAppointment;
    assert.ok(appt2 && /^LH-[A-Z0-9]{8}$/.test(appt2.code));
    assert.notEqual(appt2.code, appt1.code);
    assert.equal(byIdMap.expertSlotList.children.length, initialExpert1SlotsCount - 3);

    // === 5. Knowledge routing links to #knowledgeMeasurements & #knowledgeInterpretation ===
    await asst.submitText('glucose OGTT là gì?');
    const ogttLinks = findAllNodes(lastBotMsg(), n => n.tag === 'a');
    assert.ok(ogttLinks.some(a => a.href === '#knowledgeMeasurements'));
    assert.match(textOf(lastBotMsg()), /chưa được xác minh/i);
    // Clicking the knowledge link switches view to #knowledge & scrolls section
    const measLink = ogttLinks.find(a => a.href === '#knowledgeMeasurements');
    measLink.dispatch('click');
    assert.equal(sections.knowledge.hidden, false);
    assert.equal(knowledgeMeasurements.scrolledIntoView, 1);

    navLinks.assistant.dispatch('click');
    await asst.submitText('điểm hỗ trợ nghĩa là gì?');
    assert.ok(findAllNodes(lastBotMsg(), n => n.tag === 'a' && n.href === '#knowledgeInterpretation').length >= 1);
    await asst.submitText('giới hạn quần thể Pima');
    assert.match(textOf(lastBotMsg()), /768 phụ nữ gốc Pima/i);
    assert.ok(findAllNodes(lastBotMsg(), n => n.tag === 'a' && n.href === '#knowledgeInterpretation').length >= 1);

    // === 6. Out-of-scope clinical questions decline & offer 1-click jump to Luồng 2 ===
    for (const q of [
        'tôi nên uống thuốc gì để giảm đường huyết?',
        'kê đơn thuốc giúp tôi',
        'chẩn đoán giúp tôi bị bệnh gì',
        'liều dùng thuốc tim mạch là bao nhiêu?',
    ]) {
        await asst.submitText(q);
        const txt = textOf(lastBotMsg());
        assert.match(txt, /không thể kê đơn|ngoài phạm vi/i, 'Should refuse clinical advice for: ' + q);
        const bookCta = findAllNodes(lastBotMsg(), n => n.tag === 'button' && n.textContent.includes('Đặt lịch'))[0];
        assert.ok(bookCta, 'Refusal card must offer booking button for: ' + q);
    }
    // Click refusal CTA -> enters Luồng 2 immediately
    const refusalBookBtn = findAllNodes(lastBotMsg(), n => n.tag === 'button' && n.textContent.includes('Đặt lịch'))[0];
    refusalBookBtn.dispatch('click');
    await new Promise(r => setTimeout(r, 80));
    assert.equal(asst.getState().mode, 'book_choose_expert');

    // === 7. XSS safety: HTML tags in user input remain plain textContent ===
    await asst.triggerAction('home_menu');
    await asst.submitText('<img src=x onerror=alert(1)>');
    const userMsgs = byIdMap.assistantMessages.children.filter(c => c.classList.contains('is-user'));
    const lastUser = userMsgs[userMsgs.length - 1];
    assert.equal(findAllNodes(lastUser, n => n.tag === 'img').length, 0);
    assert.match(textOf(lastUser), /<img src=x onerror=alert\(1\)>/);

    // === 8. Reset clears conversation & state ===
    asst.reset();
    assert.equal(asst.getState().mode, 'idle');
    assert.equal(byIdMap.assistantMessages.children.length, 1);

    process.stdout.write(JSON.stringify({
        code1: appt1.code,
        code2: appt2.code,
        dxPosts: apiLog.filter(c => c.url === '/api/diagnose').length,
        apptPosts: apiLog.filter(c => c.url === '/api/appointments' && c.method === 'POST').length,
    }));
})().catch(err => {
    console.error(err);
    process.exitCode = 1;
});
"""
        refs_payload = json.dumps({
            "c5Trace": direct_c5_trace,
            "missingTrace": direct_missing_trace,
            "kidneyTrace": direct_kidney_trace,
        })
        result = subprocess.run(
            ["node", "-e", harness, str(WORKSPACE_JS), str(ASSISTANT_JS), base_url],
            input=refs_payload,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
        self.assertEqual(result.stderr, "")

        summary = json.loads(result.stdout)
        # Exactly 3 valid diagnoses via assistant (Pima Case 5, Cleveland null chol, Kidney ML-only);
        # invalid inputs (abc, 45.5, 900, 60.5) wrote 0 rows!
        self.assertEqual(summary["dxPosts"], 3)
        self.assertEqual(self._count_table("history"), 3)

        # Assistant sent 3 POST /api/appointments (1 success + 1 409 conflict + 1 recovery success)
        # Total DB appointments = 3 (appt1 + external steal + appt2); Đổi ý & 409 created 0 rows!
        self.assertEqual(summary["apptPosts"], 3)
        self.assertEqual(self._count_table("appointments"), 3)

        # Both assistant booking codes persist in temp SQLite and are retrievable via API
        for code in (summary["code1"], summary["code2"]):
            lookup = self.client.get(f"/api/appointments/{code}")
            self.assertEqual(lookup.status_code, 200)
            self.assertEqual(lookup.get_json()["code"], code)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_assistant_edge_cases_midflow_edit_409_exhausted_typed_booking_and_503(self):
        base_url = self._start_live_server()

        # Pre-book all but the last slot of Expert #4 so a single external steal exhausts Expert #4
        expert4_slots = self.client.get("/api/experts/4/slots").get_json()
        self.assertGreaterEqual(len(expert4_slots), 2)
        for slot in expert4_slots[:-1]:
            res = self.client.post("/api/appointments", json={"slot_id": slot["id"]})
            self.assertEqual(res.status_code, 201)
        last_slot_expert4 = expert4_slots[-1]
        appts_before = self._count_table("appointments")

        harness = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const [wsPath, asstPath, baseUrl, lastSlotIdStr] = process.argv.slice(1);
const lastSlotId = Number(lastSlotIdStr);

function makeNode(tag, {id = '', classes = [], attrs = {}, dataset = {}, parent = null} = {}) {
    const classSet = new Set(classes);
    const listeners = {};
    return {
        tag, id, attrs: {...attrs}, dataset: {...dataset}, parent, children: [],
        hidden: false, open: false, inert: false, disabled: false, value: '', placeholder: '',
        textContent: '', focused: 0, scrollTop: 0, scrollHeight: 300,
        validity: {badInput: false},
        style: {vars: {}, setProperty(k, v) { this.vars[k] = v; }},
        get className() { return [...classSet].join(' '); },
        set className(val) {
            classSet.clear();
            for (const tok of String(val || '').split(/\s+/).filter(Boolean)) classSet.add(tok);
        },
        classList: {
            add(...xs) { xs.forEach(x => classSet.add(x)); },
            remove(...xs) { xs.forEach(x => classSet.delete(x)); },
            toggle(x, force) {
                if (force) classSet.add(x); else classSet.delete(x);
                return Boolean(force);
            },
            contains(x) { return classSet.has(x); },
        },
        setAttribute(k, v) { this.attrs[k] = String(v); },
        getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; },
        removeAttribute(k) { delete this.attrs[k]; },
        hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); },
        addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
        focus() { this.focused++; },
        append(...items) {
            for (const item of items) {
                if (item && typeof item === 'object') item.parent = this;
                this.children.push(item);
            }
        },
        replaceChildren(...items) { this.children = []; this.append(...items); },
        closest() { return null; },
        querySelector() { return null; },
        querySelectorAll() { return []; },
    };
}

function textOf(node) {
    if (!node) return '';
    if (typeof node === 'string') return node;
    return [node.textContent, ...(node.children || []).map(textOf)].filter(Boolean).join(' ');
}

const byIdMap = {};
const reg = node => { if (node.id) byIdMap[node.id] = node; return node; };
for (const id of [
    'assistantModeBadge', 'assistantResetBtn', 'assistantMessages', 'assistantQuickReplies',
    'assistantForm', 'assistantInputHint', 'assistantInput', 'assistantSendBtn',
    'assistantContextSummary', 'assistantStartDxBtn', 'assistantStartBookBtn', 'assistantStartLookupBtn',
    'toastNotice', 'historyBody', 'historyCountBadge', 'expertList', 'expertSlotList',
]) reg(makeNode('div', {id}));

const documentObj = {
    title: '',
    getElementById: id => byIdMap[id] || null,
    createElement: tag => makeNode(tag),
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener() {},
};
const windowObj = {
    location: {hash: '#assistant'},
    history: {pushState() {}, replaceState() {}},
    scrollTo() {},
    matchMedia() { return {matches: false}; },
    addEventListener() {},
};

const context = vm.createContext({
    window: windowObj,
    document: documentObj,
    fetch: (url, opts) => fetch(baseUrl + url, opts),
    setTimeout,
    clearTimeout,
    Intl,
    URL,
});
vm.runInContext(fs.readFileSync(wsPath, 'utf8'), context);
vm.runInContext(fs.readFileSync(asstPath, 'utf8'), context);

const lastBotText = () => {
    const bots = byIdMap.assistantMessages.children.filter(c => c.classList.contains('is-bot'));
    return textOf(bots[bots.length - 1]);
};

(async () => {
    const asst = context.MedicalAssistant;
    asst.init();

    // 1. Mid-flow Pima: zero sentinel rejected, mid-flow knowledge Q&A keeps field active, mid-flow "sửa glucose" updates & resumes
    await asst.submitText('tiểu đường');
    assert.equal(asst.getState().mode, 'dx_collect_field');
    await asst.submitText('0');
    assert.equal(asst.getState().dx.fieldIndex, 0);
    assert.match(lastBotText(), /sentinel/i);
    await asst.submitText('120');
    assert.equal(asst.getState().dx.fieldIndex, 1);

    // Ask mid-flow knowledge question while prompted for BMI
    await asst.submitText('glucose OGTT là gì?');
    assert.equal(asst.getState().mode, 'dx_collect_field');
    assert.equal(asst.getState().dx.fieldIndex, 1);
    assert.match(lastBotText(), /Tiếp tục nhập BMI/i);

    // Mid-flow edit of glucose (120 -> 90), then resume BMI & age
    await asst.submitText('sửa glucose');
    assert.equal(asst.getState().mode, 'dx_edit_field');
    await asst.submitText('90');
    assert.equal(asst.getState().mode, 'dx_collect_field');
    assert.equal(asst.getState().dx.values.glucose, 90);
    assert.equal(asst.getState().dx.fieldIndex, 1);
    await asst.submitText('26');
    await asst.submitText('45');
    assert.equal(asst.getState().mode, 'dx_review');
    assert.deepEqual(JSON.parse(JSON.stringify(asst.getState().dx.values)), {glucose: 90, bmi: 26, age: 45});

    // 2. Typed Vietnamese booking flow: pick by name ("Thu Hà"), pick by time ("09:00"), escape via "menu" -> 0 bookings
    await asst.submitText('đặt lịch');
    assert.equal(asst.getState().mode, 'book_choose_expert');
    await asst.submitText('Thu Hà');
    assert.equal(asst.getState().mode, 'book_choose_slot');
    assert.equal(asst.getState().booking.selectedExpert.id, 2);
    await asst.submitText('09:00');
    assert.equal(asst.getState().mode, 'book_confirm');
    await asst.submitText('menu');
    assert.equal(asst.getState().mode, 'book_cancelled');

    // 3. 409 when 0 slots remain for Expert #4 -> gracefully falls back to book_choose_expert offering other experts
    await asst.triggerAction('start_booking');
    await asst.submitText('4');
    assert.equal(asst.getState().mode, 'book_choose_slot');
    assert.equal(asst.getState().booking.slots.length, 1);
    assert.equal(asst.getState().booking.slots[0].id, lastSlotId);

    await asst.submitText('1');
    assert.equal(asst.getState().mode, 'book_confirm');

    // External steal takes the final remaining slot of Expert #4
    const steal = await fetch(baseUrl + '/api/appointments', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({slot_id: lastSlotId}),
    });
    assert.equal(steal.status, 201);

    await asst.submitText('xác nhận');
    assert.equal(asst.getState().mode, 'book_choose_expert');
    assert.match(lastBotText(), /409/);
    assert.match(lastBotText(), /không còn khung giờ trống/i);
    // Quick replies must offer other experts to pick
    const otherChips = byIdMap.assistantQuickReplies.children.filter(c => c.dataset.assistantAction === 'book_pick_expert');
    assert.ok(otherChips.length >= 3);
})().catch(err => {
    console.error(err);
    process.exitCode = 1;
});
"""
        result = subprocess.run(
            ["node", "-e", harness, str(WORKSPACE_JS), str(ASSISTANT_JS), base_url, str(last_slot_expert4["id"])],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
        self.assertEqual(result.stderr, "")
        # Only the 1 external steal row was added (escape via menu and 409 added 0 rows)
        self.assertEqual(self._count_table("appointments"), appts_before + 1)
        # No diagnosis was submitted in this edge-case test (zero sentinel didn't hit API)
        self.assertEqual(self._count_table("history"), 0)

        # 4. Verify graceful HTTP 503 handling preserves draft values when MODELS is empty
        with patch.dict(self.module.MODELS, {}, clear=True):
            harness_503 = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const [wsPath, asstPath, baseUrl] = process.argv.slice(1);
function makeNode(tag, {id = ''} = {}) {
    const classSet = new Set();
    return {
        tag, id, attrs: {}, dataset: {}, children: [], hidden: false, disabled: false, value: '', textContent: '',
        scrollTop: 0, scrollHeight: 100, style: {setProperty() {}},
        get className() { return [...classSet].join(' '); },
        set className(val) { classSet.clear(); for (const t of String(val || '').split(/\s+/).filter(Boolean)) classSet.add(t); },
        classList: { add(...xs) { xs.forEach(x => classSet.add(x)); }, remove(...xs) { xs.forEach(x => classSet.delete(x)); }, contains(x) { return classSet.has(x); }, toggle() {} },
        setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return this.attrs[k] ?? null; },
        removeAttribute(k) { delete this.attrs[k]; }, addEventListener() {}, focus() {},
        append(...items) { this.children.push(...items); }, replaceChildren(...items) { this.children = [...items]; },
        closest() { return null; }, querySelector() { return null; }, querySelectorAll() { return []; },
    };
}
const textOf = n => !n ? '' : typeof n === 'string' ? n : [n.textContent, ...n.children.map(textOf)].filter(Boolean).join(' ');
const byIdMap = {};
for (const id of ['assistantModeBadge', 'assistantResetBtn', 'assistantMessages', 'assistantQuickReplies', 'assistantForm', 'assistantInputHint', 'assistantInput', 'assistantSendBtn', 'assistantContextSummary', 'assistantStartDxBtn', 'assistantStartBookBtn', 'assistantStartLookupBtn']) byIdMap[id] = makeNode('div', {id});
const ctx = vm.createContext({
    window: {location: {hash: ''}, history: {pushState() {}, replaceState() {}}, scrollTo() {}, matchMedia() { return {matches: false}; }, addEventListener() {}},
    document: {title: '', getElementById: id => byIdMap[id] || null, createElement: tag => makeNode(tag), querySelector: () => null, querySelectorAll: () => [], addEventListener() {}},
    fetch: (url, opts) => fetch(baseUrl + url, opts),
    setTimeout, clearTimeout, Intl, URL,
});
vm.runInContext(fs.readFileSync(wsPath, 'utf8'), ctx);
vm.runInContext(fs.readFileSync(asstPath, 'utf8'), ctx);
(async () => {
    const asst = ctx.MedicalAssistant;
    asst.init();
    await asst.submitText('tiểu đường');
    await asst.submitText('90');
    await asst.submitText('26');
    await asst.submitText('45');
    await asst.triggerAction('dx_submit');
    assert.equal(asst.getState().mode, 'dx_review');
    assert.deepEqual(JSON.parse(JSON.stringify(asst.getState().dx.values)), {glucose: 90, bmi: 26, age: 45});
    const bots = byIdMap.assistantMessages.children.filter(c => c.classList.contains('is-bot'));
    assert.match(textOf(bots[bots.length - 1]), /chưa sẵn sàng|503/i);
})().catch(err => { console.error(err); process.exitCode = 1; });
"""
            res503 = subprocess.run(
                ["node", "-e", harness_503, str(WORKSPACE_JS), str(ASSISTANT_JS), base_url],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res503.returncode, 0, f"STDERR:\n{res503.stderr}")

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_assistant_requires_explicit_confirmation_and_keeps_committed_code(self):
        base_url = self._start_live_server()
        appts_before = self._count_table("appointments")
        harness = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const [wsPath, asstPath, baseUrl] = process.argv.slice(1);
function makeNode(tag, {id = ''} = {}) {
    const classSet = new Set();
    return {
        tag, id, attrs: {}, dataset: {}, children: [], hidden: false, disabled: false, readOnly: false, value: '', textContent: '',
        scrollTop: 0, scrollHeight: 100, style: {setProperty() {}},
        get className() { return [...classSet].join(' '); },
        set className(val) { classSet.clear(); for (const t of String(val || '').split(/\s+/).filter(Boolean)) classSet.add(t); },
        classList: { add(...xs) { xs.forEach(x => classSet.add(x)); }, remove(...xs) { xs.forEach(x => classSet.delete(x)); }, contains(x) { return classSet.has(x); }, toggle() {} },
        setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return this.attrs[k] ?? null; },
        removeAttribute(k) { delete this.attrs[k]; }, addEventListener() {}, focus() {},
        append(...items) { this.children.push(...items); }, replaceChildren(...items) { this.children = [...items]; },
        closest() { return null; }, querySelector() { return null; }, querySelectorAll() { return []; },
    };
}
const byIdMap = {};
for (const id of ['assistantModeBadge', 'assistantResetBtn', 'assistantMessages', 'assistantQuickReplies', 'assistantForm', 'assistantInputHint', 'assistantInput', 'assistantSendBtn', 'assistantContextSummary', 'assistantStartDxBtn', 'assistantStartBookBtn', 'assistantStartLookupBtn']) byIdMap[id] = makeNode('div', {id});
let observedBusyDuringFetch = null;
let failSlots = false;
let releaseBooking;
let bookingGate = new Promise(resolve => { releaseBooking = resolve; });
let bookingPosts = 0;
const ctx = vm.createContext({
    window: {location: {hash: ''}, history: {pushState() {}, replaceState() {}}, scrollTo() {}, matchMedia() { return {matches: false}; }, addEventListener() {}},
    document: {title: '', getElementById: id => byIdMap[id] || null, createElement: tag => makeNode(tag), querySelector: () => null, querySelectorAll: () => [], addEventListener() {}},
    fetch: async (url, opts) => {
        if (url === '/api/experts') {
            observedBusyDuringFetch = {
                disabled: byIdMap.assistantInput.disabled,
                readOnly: byIdMap.assistantInput.readOnly,
                ariaDisabled: byIdMap.assistantInput.getAttribute('aria-disabled'),
                sendDisabled: byIdMap.assistantSendBtn.disabled,
                dxBtnDisabled: byIdMap.assistantStartDxBtn.disabled,
            };
        }
        if (failSlots && url === '/api/experts/1/slots') {
            throw new Error('Slot list temporarily unavailable');
        }
        if (url === '/api/appointments' && opts?.method === 'POST') {
            bookingPosts++;
            await bookingGate;
        }
        return fetch(baseUrl + url, opts);
    },
    setTimeout, clearTimeout, Intl, URL,
});
vm.runInContext(fs.readFileSync(wsPath, 'utf8'), ctx);
vm.runInContext(fs.readFileSync(asstPath, 'utf8'), ctx);
(async () => {
    const asst = ctx.MedicalAssistant;
    asst.init();
    await asst.submitText('đặt lịch');
    assert.deepEqual(observedBusyDuringFetch, {
        disabled: false,
        readOnly: true,
        ariaDisabled: 'true',
        sendDisabled: true,
        dxBtnDisabled: true,
    });
    assert.equal(byIdMap.assistantInput.readOnly, false);
    assert.equal(byIdMap.assistantInput.getAttribute('aria-disabled'), 'false');

    // Full title must match Expert #5 (0 open slots) without falling back to Expert #1
    await asst.submitText('TS. BS. Đặng Thảo Vy');
    assert.equal(asst.getState().mode, 'book_choose_expert');
    assert.equal(asst.getState().booking.selectedExpert.id, 5);

    // Negated confirmation ("không xác nhận") must cancel and create 0 bookings
    await asst.submitText('1');
    assert.equal(asst.getState().mode, 'book_choose_slot');
    await asst.submitText('1');
    assert.equal(asst.getState().mode, 'book_confirm');
    await asst.submitText('không xác nhận');
    assert.equal(asst.getState().mode, 'book_cancelled');
    assert.equal(bookingPosts, 0);

    await asst.triggerAction('book_pick_expert', 1);
    await asst.submitText('1');
    for (const message of [
        'Tôi muốn xem lại trước khi xác nhận',
        'Hướng dẫn tôi cách đặt lịch',
        'Xác nhận đặt lịch?',
        'Glucose OGTT là gì?',
    ]) {
        await asst.submitText(message);
        assert.equal(asst.getState().mode, 'book_confirm');
        assert.equal(bookingPosts, 0);
    }

    failSlots = true;
    await asst.triggerAction('book_reselect_slot');
    assert.equal(asst.getState().booking.pendingSlot, null);
    await asst.submitText('xác nhận');
    await asst.triggerAction('book_confirm_yes');
    assert.equal(bookingPosts, 0);

    failSlots = false;
    await asst.triggerAction('book_pick_expert', 1);
    await asst.submitText('1');
    ctx.MedicalWorkspace.syncAfterBooking = async () => {
        throw new Error('Direct view refresh failed');
    };
    const confirmation = asst.submitText('Xác nhận đặt lịch!');
    assert.equal(byIdMap.assistantResetBtn.disabled, true);
    asst.reset();
    await asst.triggerAction('book_confirm_yes');
    assert.equal(bookingPosts, 1);
    releaseBooking();
    await confirmation;
    assert.equal(asst.getState().mode, 'book_done');
    assert.match(asst.getState().booking.lastAppointment.code, /^LH-[A-Z0-9]{8}$/);
    assert.equal(byIdMap.assistantResetBtn.disabled, false);
    await asst.triggerAction('book_confirm_yes');
    assert.equal(bookingPosts, 1);

    // Finish the old conflict's cross-view refresh while a new confirmation is still writing.
    await asst.submitText('đặt lịch');
    await asst.submitText('1');
    const [contestedSlot, replacementSlot] = asst.getState().booking.slots;
    await asst.triggerAction('book_pick_slot', contestedSlot.id);
    const competingResponse = await fetch(baseUrl + '/api/appointments', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({slot_id: contestedSlot.id}),
    });
    assert.equal(competingResponse.status, 201);

    let finishExpertRefresh;
    const expertRefresh = new Promise(resolve => { finishExpertRefresh = resolve; });
    ctx.MedicalWorkspace.syncAfterBooking = () => expertRefresh;
    const conflict = asst.triggerAction('book_confirm_yes');
    let reconfirmation;
    try {
        for (let attempt = 0; attempt < 200 && asst.getState().mode !== 'book_choose_slot'; attempt++) {
            await new Promise(resolve => setTimeout(resolve, 10));
        }
        assert.equal(asst.getState().mode, 'book_choose_slot');
        assert.equal(asst.getState().booking.slots.some(slot => slot.id === contestedSlot.id), false);
        await asst.triggerAction('book_pick_slot', replacementSlot.id);
        assert.equal(bookingPosts, 2);

        bookingGate = new Promise(resolve => { releaseBooking = resolve; });
        reconfirmation = asst.triggerAction('book_confirm_yes');
        assert.equal(bookingPosts, 3);
        assert.equal(byIdMap.assistantResetBtn.disabled, true);
        finishExpertRefresh();
        await conflict;
        assert.equal(byIdMap.assistantResetBtn.disabled, true, 'Old slot refresh unlocked the newer write');
        await asst.triggerAction('book_confirm_no');
        asst.reset();
        assert.equal(asst.getState().mode, 'book_confirm');
    } finally {
        finishExpertRefresh();
        releaseBooking();
        await Promise.all([conflict, reconfirmation]);
    }
    assert.equal(bookingPosts, 3);
    assert.equal(asst.getState().mode, 'book_done');
    assert.equal(asst.getState().booking.lastAppointment.slot_id, replacementSlot.id);

    byIdMap.assistantInput.value = 'Bản nháp';
    asst.reset();
    assert.equal(byIdMap.assistantInput.value, '');
})().catch(err => { console.error(err); process.exitCode = 1; });
"""
        result = subprocess.run(
            ["node", "-e", harness, str(WORKSPACE_JS), str(ASSISTANT_JS), base_url],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
        self.assertEqual(result.stderr, "")
        self.assertEqual(self._count_table("appointments"), appts_before + 3)


if __name__ == "__main__":
    unittest.main()
