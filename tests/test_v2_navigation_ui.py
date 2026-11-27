"""Verify V2-02 homepage, knowledge content, 6-view navigation, and zero regressions."""

from contextlib import chdir, closing
from html.parser import HTMLParser
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from medical_expert.web.diseases import DISEASES


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_JS = ROOT / 'medical_expert/web/static/workspace.js'
EXPECTED_SOURCES = (
    'https://archive.ics.uci.edu/dataset/45/heart+disease',
    'https://www.openml.org/d/37',
    'https://pmc.ncbi.nlm.nih.gov/articles/PMC2245318/',
    'https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset',
    'https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease',
)


class _DomNode:
    def __init__(self, tag, attrs, parent=None):
        self.tag = tag
        self.attrs = dict(attrs)
        self.parent = parent
        self.children = []
        self.text_parts = []

    @property
    def classes(self):
        return set(self.attrs.get('class', '').split())

    def text(self):
        parts = list(self.text_parts)
        for child in self.children:
            parts.append(child.text())
        return ' '.join(' '.join(parts).split())

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


class _DomBuilder(HTMLParser):
    VOID = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = _DomNode('document', {})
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
    return next((n for n in root.walk() if n.attrs.get('id') == element_id), None)


def find_all(root, predicate):
    return [n for n in root.walk() if predicate(n)]


class V2NavigationHtmlAndApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.startup_db = cls.directory / 'startup.db'
        spec = importlib.util.spec_from_file_location('v2_nav_test_app', ROOT / 'medical_expert/web/app.py')
        cls.module = importlib.util.module_from_spec(spec)
        with chdir(cls.directory), patch.dict(os.environ, MEDICAL_HISTORY_DB=str(cls.startup_db)):
            spec.loader.exec_module(cls.module)
        cls.module.app.template_folder = str(ROOT / 'medical_expert/web/templates')
        cls.module.app.static_folder = str(ROOT / 'medical_expert/web/static')

    def setUp(self):
        self.enterContext(chdir(self.directory))
        db_dir = Path(self.enterContext(TemporaryDirectory()))
        self.db_path = db_dir / 'history.db'
        self.enterContext(patch.dict(self.module.app.config, DATABASE=str(self.db_path)))
        self.module.init_db()
        models = {
            'cleveland': Mock(variant='gaussian_nb', score=Mock(return_value=0.55)),
            'pima': Mock(variant='knn', score=Mock(return_value=1 / 7)),
            'ilpd': Mock(variant='logistic', score=Mock(return_value=0.62)),
            'ckd': Mock(variant='decision_tree', score=Mock(return_value=0.35)),
        }
        self.enterContext(patch.dict(self.module.MODELS, models, clear=True))
        self.client = self.module.app.test_client()

    def count_history(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            return conn.execute('SELECT COUNT(*) FROM history').fetchone()[0]

    def get_dom(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        return parse_html(response.get_data(as_text=True))

    def test_homepage_default_landing_ctas_disclaimers_and_offline_assets(self):
        dom = self.get_dom()

        # Offline-ready: no external script/stylesheet CDN links
        for tag, attr in (('script', 'src'), ('link', 'href')):
            for node in find_all(dom, lambda n, t=tag, a=attr: n.tag == t and a in n.attrs):
                self.assertFalse(
                    node.attrs[attr].startswith(('http://', 'https://', '//')),
                    f'Unexpected external asset {tag}[{attr}]={node.attrs[attr]}',
                )

        # Single H1 on the page and #home visible by default while other views start hidden
        h1_nodes = find_all(dom, lambda n: n.tag == 'h1')
        self.assertEqual(len(h1_nodes), 1)
        self.assertEqual(h1_nodes[0].attrs.get('id'), 'homeTitle')

        home = by_id(dom, 'home')
        self.assertIsNotNone(home)
        self.assertNotIn('hidden', home.attrs)
        for hidden_id in ('knowledge', 'datasetContext', 'workspace', 'models', 'experts', 'assistant', 'history'):
            node = by_id(dom, hidden_id)
            self.assertIsNotNone(node, f'Missing #{hidden_id}')
            self.assertIn('hidden', node.attrs, f'#{hidden_id} should start hidden when #home is default')

        # Prominent CTAs on homepage
        demo_cta = by_id(home, 'homeDemoBtn')
        experts_cta = by_id(home, 'homeExpertsBtn')
        self.assertIsNotNone(demo_cta)
        self.assertIn('Xem ca minh họa', demo_cta.text())
        self.assertIsNotNone(experts_cta)
        self.assertIn('Xem lịch chuyên gia', experts_cta.text())
        self.assertEqual(experts_cta.attrs.get('href'), '#experts')
        self.assertEqual(experts_cta.attrs.get('data-view-link'), 'experts')

        # Educational product + demo expert/appointment notice
        home_text = home.text().lower()
        self.assertIn('sản phẩm học tập', home_text)
        self.assertIn('không phải tư vấn', home_text)
        self.assertIn('dữ liệu demo', home_text)

        # Quick links to Knowledge, Workspace, Models, Experts, Assistant, History
        quick_targets = {a.attrs.get('data-view-link') for a in find_all(home, lambda n: n.tag == 'a')}
        self.assertTrue({'knowledge', 'workspace', 'models', 'experts', 'assistant', 'history'}.issubset(quick_targets))

    def test_header_nav_reaches_all_seven_views_and_preserves_shell_controls(self):
        dom = self.get_dom()
        nav = next((n for n in dom.walk() if n.tag == 'nav' and 'view-nav' in n.classes), None)
        self.assertIsNotNone(nav)

        nav_links = find_all(nav, lambda n: n.tag == 'a')
        self.assertEqual(
            [(a.attrs.get('href'), a.attrs.get('data-view-link')) for a in nav_links],
            [
                ('#home', 'home'),
                ('#knowledge', 'knowledge'),
                ('#workspace', 'workspace'),
                ('#models', 'models'),
                ('#experts', 'experts'),
                ('#assistant', 'assistant'),
                ('#history', 'history'),
            ],
        )
        self.assertEqual(nav_links[0].attrs.get('aria-current'), 'page')
        for link in nav_links[1:]:
            self.assertNotIn('aria-current', link.attrs)

        label_by_view = {a.attrs['data-view-link']: a.text() for a in nav_links}
        self.assertIn('Thực nghiệm', label_by_view['models'])
        self.assertIn('Chuyên gia & lịch', label_by_view['experts'])
        self.assertIn('Trợ lý', label_by_view['assistant'])

        for required_id in (
            'skipToMain', 'mainContent', 'viewAllToggle', 'themeToggle', 'glossaryTrigger',
            'glossaryPopover', 'diseaseTabs', 'diagnosisForm', 'emptyState', 'resultSection',
            'traceResult', 'livePipeline', 'modelStatus', 'modelTable', 'historyBody',
        ):
            self.assertIsNotNone(by_id(dom, required_id), f'Missing #{required_id}')

        skip_link = by_id(dom, 'skipToMain')
        self.assertEqual(skip_link.parent.tag, 'body')
        self.assertEqual(by_id(dom, 'mainContent').attrs.get('tabindex'), '-1')

    def test_knowledge_sections_citations_unverified_notes_and_glossary_consistency(self):
        dom = self.get_dom()
        knowledge = by_id(dom, 'knowledge')
        self.assertIsNotNone(knowledge)

        measurements = by_id(knowledge, 'knowledgeMeasurements')
        interpretation = by_id(knowledge, 'knowledgeInterpretation')
        self.assertIsNotNone(measurements)
        self.assertIsNotNone(interpretation)

        # (a) Measurements: Cleveland, Pima OGTT + unverified unit, ILPD, CKD
        meas_text = measurements.text()
        meas_lower = meas_text.lower()
        for phrase in (
            'trestbps', 'mmhg', 'chol', 'mg/dl', 'thalach',
            'glucose huyết tương hai giờ trong nghiệm pháp dung nạp glucose đường uống (ogtt)',
            'đơn vị cột nguồn chưa được xác minh',
            'bmi', 'kg/m²',
            'bilirubin', 'albumin',
            'creatinine', 'chưa xác minh tâm thu hay tâm trương',
        ):
            self.assertIn(phrase, meas_lower, f'Missing measurement guidance phrase: {phrase}')

        # (b) Support score, null handling, continuous fuzzy vs V1 boolean, population limits
        interp_lower = interpretation.text().lower()
        for phrase in (
            'điểm hỗ trợ lớp dương chưa hiệu chỉnh',
            'không phải xác suất mắc bệnh lâm sàng',
            'trung vị học từ tập train',
            'trạng thái chưa biết',
            'cf gốc × μ',
            'μ > 50%',
            'phụ nữ gốc pima từ 21 tuổi',
            'phoenix, arizona',
        ):
            self.assertIn(phrase, interp_lower, f'Missing interpretation phrase: {phrase}')

        # Every knowledge card must carry clickable source citation links, and all 5 required URLs appear
        cards = find_all(knowledge, lambda n: n.tag == 'article' and 'knowledge-card' in n.classes)
        self.assertEqual(len(cards), 8)
        found_urls = set()
        for card in cards:
            footer = next((n for n in card.walk() if n.tag == 'footer' and 'source-footer' in n.classes), None)
            self.assertIsNotNone(footer, f'Knowledge card missing source footer: {card.text()[:60]}')
            links = find_all(footer, lambda n: n.tag == 'a' and n.attrs.get('href', '').startswith('https://'))
            self.assertGreaterEqual(len(links), 1, f'Knowledge card footer has no external source link: {card.text()[:60]}')
            for link in links:
                found_urls.add(link.attrs['href'])
                rel_tokens = set(link.attrs.get('rel', '').split())
                self.assertTrue({'noopener', 'noreferrer'}.issubset(rel_tokens))

        for url in EXPECTED_SOURCES:
            self.assertIn(url, found_urls, f'Missing required source URL in #knowledge: {url}')

        # Glossary popover matches continuous fuzzy engine and notes V1 locked boolean rule
        glossary = by_id(dom, 'glossaryPopover')
        self.assertIsNotNone(glossary)
        glossary_text = glossary.text()
        self.assertIn('α = min(μ_i) > 0', glossary_text)
        self.assertIn('CF = CF gốc × α', glossary_text)
        self.assertIn('μ > 50%', glossary_text)

    def test_experts_section_is_clearly_demo_preserves_hooks_and_serves_live_api(self):
        dom = self.get_dom()
        experts = by_id(dom, 'experts')
        self.assertIsNotNone(experts)
        experts_lower = experts.text().lower()
        self.assertIn('dữ liệu demo', experts_lower)
        self.assertIn('đặt lịch trực tiếp', experts_lower)

        for hook_id in (
            'expertsStatus', 'expertList', 'expertSlotsPanel', 'expertSlotList',
            'bookingConfirmPanel', 'bookingResultPanel',
            'appointmentLookupPanel', 'appointmentLookupResult',
        ):
            self.assertIsNotNone(by_id(experts, hook_id), f'Missing V2-03 mount hook #{hook_id}')

        # V2-03 booking API is now live on the temp SQLite database
        res = self.client.get('/api/experts')
        self.assertEqual(res.status_code, 200)
        self.assertGreaterEqual(len(res.get_json()), 4)

    def test_zero_regression_four_diseases_ca5_missing_and_out_of_range_on_temp_db(self):
        # All 4 disease forms return valid trace and write history
        for disease in ('heart', 'diabetes', 'liver', 'kidney'):
            payload = {
                'disease': disease,
                'inputs': {f['key']: f['default'] for f in DISEASES[disease]['fields']},
            }
            before = self.count_history()
            res = self.client.post('/api/diagnose', json=payload)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(self.count_history(), before + 1)

        # Ca 5 (Pima continuous fuzzy: glucose=90, bmi=26 -> mu=1/7, rule=0.05, ML=1/7, combined=0.1857)
        before_c5 = self.count_history()
        c5 = self.client.post('/api/diagnose', json={
            'disease': 'diabetes',
            'inputs': {'glucose': 90, 'bmi': 26, 'age': 45},
        })
        self.assertEqual(c5.status_code, 200)
        trace_c5 = c5.get_json()['trace']
        self.assertAlmostEqual(trace_c5['ml']['score'], 1 / 7, places=6)
        self.assertAlmostEqual(trace_c5['result']['rule_score'], 0.05, places=6)
        self.assertAlmostEqual(trace_c5['result']['combined_score'], 0.05 + (1 / 7) * 0.95, places=6)
        self.assertEqual(trace_c5['result']['predicted_label'], 0)
        self.assertEqual(self.count_history(), before_c5 + 1)

        # Missing feature (null): ML runs, rule sees unknown fact and skips target rule
        before_missing = self.count_history()
        missing = self.client.post('/api/diagnose', json={
            'disease': 'heart',
            'inputs': {'age': 60, 'bp': 135, 'chol': None},
        })
        self.assertEqual(missing.status_code, 200)
        trace_m = missing.get_json()['trace']
        chol_fact = next(f for f in trace_m['facts'] if f['feature'] == 'chol')
        self.assertIsNone(chol_fact['value'])
        self.assertIsNone(chol_fact['membership'])
        self.assertIsNone(chol_fact['value_boolean'])
        self.assertEqual(trace_m['result']['rule_status'], 'no_matching_target_rule')
        self.assertEqual(self.count_history(), before_missing + 1)

        # Out-of-range case: returns 400 with field error and does NOT insert into history
        before_bad = self.count_history()
        bad = self.client.post('/api/diagnose', json={
            'disease': 'heart',
            'inputs': {'age': 60, 'bp': 135, 'chol': 900},
        })
        self.assertEqual(bad.status_code, 400)
        self.assertIn('inputs.chol', bad.get_json()['errors'])
        self.assertEqual(self.count_history(), before_bad)


@unittest.skipUnless(shutil.which('node'), 'node is not installed')
class V2NavigationClientScriptTests(unittest.TestCase):
    def test_six_view_navigation_hash_sync_all_page_toggle_and_sample_case_cta(self):
        harness = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function makeNode(tag, {id = '', classes = [], attrs = {}, dataset = {}, parent = null} = {}) {
    const classSet = new Set(classes);
    const listeners = {};
    const node = {
        tag, id, attrs: {...attrs}, dataset: {...dataset}, parent, children: [],
        hidden: false, open: false, inert: false, disabled: false, value: '', placeholder: '',
        textContent: '', focused: 0, submitted: 0,
        validity: {badInput: false},
        style: {vars: {}, setProperty(k, v) { this.vars[k] = v; }},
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
                cur = cur.parent;
            }
            return null;
        },
        querySelector(sel) {
            const all = this.querySelectorAll(sel);
            return all[0] || null;
        },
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
                        (sel === 'input[type="number"]' && child.tag === 'input' && child.type === 'number');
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

const byIdMap = {};
const register = node => { if (node.id) byIdMap[node.id] = node; return node; };

const skipToMain = register(makeNode('a', {id: 'skipToMain', attrs: {href: '#mainContent'}}));
const mainContent = register(makeNode('main', {id: 'mainContent', attrs: {tabindex: '-1'}}));
const viewNav = register(makeNode('nav', {classes: ['view-nav']}));
const navLinks = {};
for (const view of ['home', 'knowledge', 'workspace', 'models', 'experts', 'history']) {
    const a = makeNode('a', {attrs: {href: '#' + view}, dataset: {viewLink: view}, parent: viewNav});
    viewNav.append(a);
    navLinks[view] = a;
}
const homeExpertsBtn = register(makeNode('a', {id: 'homeExpertsBtn', attrs: {href: '#experts'}, dataset: {viewLink: 'experts'}}));
const homeDemoBtn = register(makeNode('button', {id: 'homeDemoBtn'}));
const knowledgeDemoBtn = register(makeNode('button', {id: 'knowledgeDemoBtn'}));
const viewAllToggle = register(makeNode('button', {id: 'viewAllToggle', attrs: {'aria-pressed': 'false'}}));
const activeModelPill = register(makeNode('button', {id: 'activeModelPill'}));
const themeToggle = register(makeNode('button', {id: 'themeToggle'}));
const schemeMeta = makeNode('meta', {attrs: {name: 'color-scheme', content: 'light dark'}});
schemeMeta.content = 'light dark';

const sections = {};
const headings = {};
for (const [view, titleId] of [
    ['home', 'homeTitle'], ['knowledge', 'knowledgeTitle'], ['workspace', 'workspaceTitle'],
    ['models', 'modelsTitle'], ['experts', 'expertsTitle'], ['history', 'historyTitle'],
]) {
    sections[view] = register(makeNode('section', {id: view, classes: ['view-section'], dataset: {view}}));
    headings[view] = register(makeNode('h2', {id: titleId}));
}
const knowledgeMeasurements = register(makeNode('section', {id: 'knowledgeMeasurements', parent: sections.knowledge}));
sections.knowledge.append(knowledgeMeasurements);
const datasetContext = register(makeNode('div', {id: 'datasetContext'}));
for (const id of [
    'diseaseTabs', 'presetList', 'activePresetName', 'groupName', 'outputDataset', 'modelDataset',
    'inputInfoDataset', 'techDetails', 'emptyState', 'waitNodeInputs', 'waitNodeModel',
    'waitNodeRules', 'waitRulePreview', 'waitInputChips', 'loading', 'resultSection', 'staleNotice',
    'diagnosisErrors', 'toastNotice', 'formErrorAnnouncer', 'modelStatus', 'modelTable',
    'modelChart', 'treeSection', 'treeRules', 'treeCards', 'activeModelBrief', 'modelCountBadge',
    'historyBody', 'historyCountBadge', 'presetPickerPopover', 'glossaryPopover',
    'inputInfoPopover', 'supportScoreInfo', 'modelsInfoPopover', 'treeInfoPopover', 'historyInfoPopover',
]) {
    register(makeNode('div', {id}));
}
byIdMap.modelTable.tBodies = [{rows: [], replaceChildren() {}}];
byIdMap.modelTable.tHead = {rows: [{cells: []}], querySelector() { return null; }, addEventListener() {}};
byIdMap.emptyState.append(makeNode('div', {classes: ['flow']}));

const diagnosisForm = register(makeNode('form', {id: 'diagnosisForm'}));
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

const windowListeners = {};
const storage = new Map();
const pushLog = [];
const scrollLog = [];
const windowObj = {
    location: {hash: ''},
    history: {
        pushState(state, _, url) { pushLog.push(url); windowObj.location.hash = url; },
        replaceState(state, _, url) { windowObj.location.hash = url; },
    },
    scrollTo(x, y) { scrollLog.push([x, y]); },
    matchMedia() { return {matches: false}; },
    addEventListener(type, fn) { (windowListeners[type] ||= []).push(fn); },
    dispatch(type) { for (const fn of windowListeners[type] || []) fn({}); },
};
const documentObj = {
    title: '',
    getElementById: id => byIdMap[id] || null,
    createElement: tag => makeNode(tag),
    querySelector(sel) {
        if (sel === 'meta[name="color-scheme"]') return schemeMeta;
        return null;
    },
    querySelectorAll(sel) {
        if (sel === '.view-section') return Object.values(sections);
        if (sel === '[data-view-link]') return [...Object.values(navLinks), homeExpertsBtn];
        return [];
    },
    addEventListener() {},
};
const localStorageObj = {
    getItem: k => storage.has(k) ? storage.get(k) : null,
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: k => storage.delete(k),
};

const context = vm.createContext({
    window: windowObj,
    document: documentObj,
    localStorage: localStorageObj,
    setTimeout,
    clearTimeout,
    Intl,
});
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);

const catalog = {
    heart: {name: 'Bệnh Tim Mạch', dataset: 'cleveland', has_target_rules: true, fields: [
        {key: 'age', label: 'Tuổi', min: 20, max: 85, default: 50},
        {key: 'bp', label: 'Huyết áp', min: 90, max: 200, default: 130},
        {key: 'chol', label: 'Cholesterol', min: 150, max: 400, default: 240},
    ]},
    diabetes: {name: 'Bệnh Tiểu Đường', dataset: 'pima', has_target_rules: true, fields: [
        {key: 'glucose', label: 'Glucose OGTT', min: 70, max: 250, default: 120},
        {key: 'bmi', label: 'BMI', min: 15, max: 50, default: 28, step: 0.1},
        {key: 'age', label: 'Tuổi', min: 20, max: 85, default: 45},
    ]},
    liver: {name: 'Bệnh Gan', dataset: 'ilpd', has_target_rules: false, fields: [
        {key: 'bilirubin', label: 'Bilirubin', min: 0.3, max: 10, default: 1.0, step: 0.1},
        {key: 'albumin', label: 'Albumin', min: 2, max: 6, default: 4.0, step: 0.1},
        {key: 'age', label: 'Tuổi', min: 20, max: 85, default: 45},
    ]},
    kidney: {name: 'Bệnh Thận', dataset: 'ckd', has_target_rules: false, fields: [
        {key: 'creatinine', label: 'Creatinine', min: 0.4, max: 10, default: 1.2, step: 0.1},
        {key: 'bp', label: 'Huyết áp', min: 50, max: 200, default: 80},
        {key: 'age', label: 'Tuổi', min: 20, max: 85, default: 45},
    ]},
};
const diagnoseCalls = [];
let resolveDiseases;
context.fetchJson = async url => {
    if (url === '/api/diseases') return new Promise(resolve => { resolveDiseases = resolve; });
    if (url.startsWith('/api/model_stats/')) return {stats: [{name: 'KNN', f1: 66.55, cv_std: 3.1}], selected_model_name: 'KNN', tree_rules: ''};
    if (url === '/api/history') return [];
    if (url === '/api/diagnose') { diagnoseCalls.push(url); return {}; }
    throw new Error('Unexpected fetch: ' + url);
};

// 1. Start app once (real startup sequence); default landing view is #home before /api/diseases resolves
const startPromise = context.start();
assert.equal(sections.home.hidden, false);
assert.equal(sections.knowledge.hidden, true);
assert.equal(sections.workspace.hidden, true);
assert.equal(sections.models.hidden, true);
assert.equal(sections.experts.hidden, true);
assert.equal(sections.history.hidden, true);
assert.equal(datasetContext.hidden, true);
assert.equal(navLinks.home.getAttribute('aria-current'), 'page');
assert.match(documentObj.title, /^Trang chủ/);

// 2. Navigate across all 6 views via links + verify datasetContext visibility & hash sync
for (const [view, expectDatasetVisible] of [
    ['knowledge', false],
    ['workspace', true],
    ['models', true],
    ['experts', false],
    ['history', false],
    ['home', false],
]) {
    navLinks[view].dispatch('click');
    assert.equal(sections[view].hidden, false, `${view} should be visible`);
    assert.equal(datasetContext.hidden, !expectDatasetVisible, `datasetContext on ${view}`);
    assert.equal(navLinks[view].getAttribute('aria-current'), 'page');
    assert.equal(windowObj.location.hash, '#' + view);
    assert.ok(headings[view].focused >= 1, `${view} heading should be focused`);
}

// 3. Homepage CTA "Xem lịch chuyên gia" jumps directly to #experts
homeExpertsBtn.dispatch('click');
assert.equal(sections.experts.hidden, false);
assert.equal(sections.home.hidden, true);
assert.equal(windowObj.location.hash, '#experts');

// 4. Skip-link & #mainContent hash preserve active view and focus heading instead of resetting to #home
navLinks.knowledge.dispatch('click');
const knFocusBefore = headings.knowledge.focused;
const skipEv = {};
skipToMain.dispatch('click', skipEv);
assert.equal(skipEv.defaultPrevented, true);
assert.equal(sections.knowledge.hidden, false);
assert.equal(sections.home.hidden, true);
assert.equal(headings.knowledge.focused, knFocusBefore + 1);
windowObj.location.hash = '#mainContent';
windowObj.dispatch('hashchange');
assert.equal(sections.knowledge.hidden, false);
assert.equal(sections.home.hidden, true);

// 5. Sub-section anchor resolves to owning view (#knowledge), while unknown hash falls back to #home
windowObj.location.hash = '#knowledgeMeasurements';
windowObj.dispatch('hashchange');
assert.equal(sections.knowledge.hidden, false);
assert.equal(sections.home.hidden, true);
assert.equal(knowledgeMeasurements.scrolledIntoView, 1);
windowObj.location.hash = '#unknown-section';
windowObj.dispatch('hashchange');
assert.equal(sections.home.hidden, false);

// 6. Browser Back (popstate) leaving #workspace closes view-scoped popovers
navLinks.workspace.dispatch('click');
byIdMap.presetPickerPopover.classList.add('is-open');
byIdMap.inputInfoPopover.classList.add('is-open');
windowObj.location.hash = '#home';
windowObj.dispatch('popstate');
assert.equal(sections.home.hidden, false);
assert.equal(byIdMap.presetPickerPopover.classList.contains('is-open'), false);
assert.equal(byIdMap.inputInfoPopover.classList.contains('is-open'), false);

// 7. View-all toggle shows all 6 sections + datasetContext and restores single view on toggle off
viewAllToggle.dispatch('click');
assert.equal(viewAllToggle.getAttribute('aria-pressed'), 'true');
assert.equal(datasetContext.hidden, false);
for (const sec of Object.values(sections)) assert.equal(sec.hidden, false);
assert.equal(navLinks.home.getAttribute('aria-current'), null);
viewAllToggle.dispatch('click');
assert.equal(viewAllToggle.getAttribute('aria-pressed'), 'false');
assert.equal(sections.home.hidden, false);
assert.equal(sections.knowledge.hidden, true);
assert.equal(datasetContext.hidden, true);

// 8. Theme toggle still switches scheme cleanly
themeToggle.dispatch('click');
assert.equal(schemeMeta.content, 'dark');
assert.equal(storage.get('color-scheme'), 'dark');
themeToggle.dispatch('click');
assert.equal(schemeMeta.content, 'light dark');
assert.equal(storage.has('color-scheme'), false);

// 9. Pre-load sample CTA clicked before /api/diseases resolves: navigating away cancels queued preset; staying loads c5
homeDemoBtn.dispatch('click');
assert.equal(sections.workspace.hidden, false);
assert.equal(vm.runInContext('pendingSamplePresetId', context), 'c5');
navLinks.experts.dispatch('click');
assert.equal(sections.experts.hidden, false);
assert.equal(vm.runInContext('pendingSamplePresetId', context), null);
// Re-click #homeDemoBtn before catalog resolves -> switches to workspace & queues c5
navLinks.home.dispatch('click');
homeDemoBtn.dispatch('click');
assert.equal(sections.workspace.hidden, false);
assert.equal(vm.runInContext('pendingSamplePresetId', context), 'c5');

(async () => {
    resolveDiseases(catalog);
    await startPromise;
    // Queued c5 should now be loaded on diabetes form, ready to run without auto-submitting
    assert.equal(diagnosisForm.elements.namedItem('inputs.glucose').value, '90');
    assert.equal(diagnosisForm.elements.namedItem('inputs.bmi').value, '26');
    assert.equal(diagnosisForm.elements.namedItem('inputs.age').value, '45');
    assert.match(byIdMap.activePresetName.textContent, /Ca 5/);
    assert.equal(byIdMap.emptyState.hidden, false);
    assert.equal(diagnosisForm.submitted, 0);
    assert.equal(diagnoseCalls.length, 0);

    // Clicking #homeDemoBtn after startup from #home navigates & preloads Ca 5 ready to run
    navLinks.home.dispatch('click');
    assert.equal(sections.home.hidden, false);
    homeDemoBtn.dispatch('click');
    assert.equal(sections.workspace.hidden, false);
    assert.equal(datasetContext.hidden, false);
    assert.equal(diagnosisForm.elements.namedItem('inputs.glucose').value, '90');
    assert.equal(diagnosisForm.elements.namedItem('inputs.bmi').value, '26');
    assert.equal(diagnosisForm.submitted, 0);

    // Clicking #homeDemoBtn or #knowledgeDemoBtn while in Xem toàn trang exits all-page mode cleanly
    navLinks.home.dispatch('click');
    viewAllToggle.dispatch('click');
    assert.equal(viewAllToggle.getAttribute('aria-pressed'), 'true');
    const wsFocusBefore = headings.workspace.focused;
    homeDemoBtn.dispatch('click');
    assert.equal(viewAllToggle.getAttribute('aria-pressed'), 'false');
    assert.equal(sections.workspace.hidden, false);
    assert.equal(sections.home.hidden, true);
    assert.equal(headings.workspace.focused, wsFocusBefore + 1);

    viewAllToggle.dispatch('click');
    assert.equal(viewAllToggle.getAttribute('aria-pressed'), 'true');
    knowledgeDemoBtn.dispatch('click');
    assert.equal(viewAllToggle.getAttribute('aria-pressed'), 'false');
    assert.equal(sections.workspace.hidden, false);
    assert.equal(sections.knowledge.hidden, true);

    // All 4 disease tabs can be selected cleanly after returning to workspace
    for (const tab of byIdMap.diseaseTabs.children) {
        tab.dispatch('click');
        assert.equal(tab.getAttribute('aria-pressed'), 'true');
    }
})().catch(err => { console.error(err); process.exitCode = 1; });
"""
        result = subprocess.run(
            ['node', '-e', harness, str(WORKSPACE_JS)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, '')


if __name__ == '__main__':
    unittest.main()
