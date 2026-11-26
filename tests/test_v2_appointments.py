"""Comprehensive backend, concurrency, restart-persistence, and UI tests for V2-03."""

from contextlib import chdir, closing
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import Mock, patch

from medical_expert.web.appointments import (
    DEMO_EXPERTS,
    DEMO_SLOTS,
    init_appointments_db,
)


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_JS = ROOT / 'medical_expert/web/static/workspace.js'
ISO_VN_RE = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+07:00$')


class V2AppointmentsBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.startup_db = cls.directory / 'startup.db'
        spec = importlib.util.spec_from_file_location('v2_appt_test_app', ROOT / 'medical_expert/web/app.py')
        cls.module = importlib.util.module_from_spec(spec)
        with chdir(cls.directory), patch.dict(os.environ, MEDICAL_HISTORY_DB=str(cls.startup_db)):
            spec.loader.exec_module(cls.module)
        cls.module.app.template_folder = str(ROOT / 'medical_expert/web/templates')
        cls.module.app.static_folder = str(ROOT / 'medical_expert/web/static')

    def setUp(self):
        self.enterContext(chdir(self.directory))
        db_dir = Path(self.enterContext(TemporaryDirectory()))
        self.db_path = db_dir / 'appointments.db'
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

    def test_schema_foreign_keys_and_unique_constraints_enforced(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute('PRAGMA foreign_keys = ON')

            expert_cols = [row[1] for row in conn.execute('PRAGMA table_info(experts)').fetchall()]
            slot_cols = [row[1] for row in conn.execute('PRAGMA table_info(slots)').fetchall()]
            appt_cols = [row[1] for row in conn.execute('PRAGMA table_info(appointments)').fetchall()]

            self.assertEqual(expert_cols, ['id', 'name', 'specialty'])
            self.assertEqual(slot_cols, ['id', 'expert_id', 'starts_at'])
            self.assertEqual(appt_cols, ['id', 'code', 'slot_id', 'created_at'])

            # Duplicate (expert_id, starts_at) in slots must fail
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    'INSERT INTO slots (expert_id, starts_at) VALUES (?, ?)',
                    DEMO_SLOTS[0],
                )

            # Invalid expert_id FK in slots must fail
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    'INSERT INTO slots (expert_id, starts_at) VALUES (?, ?)',
                    (9999, '2026-12-09T09:00:00+07:00'),
                )

            # Invalid slot_id FK in appointments must fail
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    'INSERT INTO appointments (code, slot_id, created_at) VALUES (?, ?, ?)',
                    ('LH-FKTEST01', 99999, '2026-11-27T09:00:00+07:00'),
                )

            # UNIQUE(slot_id) and UNIQUE(code) in appointments must both fail on duplicate
            conn.execute(
                'INSERT INTO appointments (code, slot_id, created_at) VALUES (?, ?, ?)',
                ('LH-UNIQ0001', 1, '2026-11-27T09:00:00+07:00'),
            )
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    'INSERT INTO appointments (code, slot_id, created_at) VALUES (?, ?, ?)',
                    ('LH-UNIQ0002', 1, '2026-11-27T09:01:00+07:00'),
                )
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    'INSERT INTO appointments (code, slot_id, created_at) VALUES (?, ?, ?)',
                    ('LH-UNIQ0001', 2, '2026-11-27T09:01:00+07:00'),
                )

    def test_idempotent_seed_preserves_existing_history_and_appointments(self):
        diag = self.client.post('/api/diagnose', json={
            'disease': 'diabetes',
            'inputs': {'glucose': 90, 'bmi': 26, 'age': 45},
        })
        self.assertEqual(diag.status_code, 200)

        slots_before = self.client.get('/api/experts/1/slots').get_json()
        booked_slot_id = slots_before[0]['id']
        created = self.client.post('/api/appointments', json={'slot_id': booked_slot_id})
        self.assertEqual(created.status_code, 201)
        code = created.get_json()['code']

        # Repeatedly re-run init_db() and init_appointments_db()
        for _ in range(3):
            self.module.init_db()
            init_appointments_db(str(self.db_path))

        experts = self.client.get('/api/experts').get_json()
        self.assertEqual(len(experts), len(DEMO_EXPERTS))

        with closing(sqlite3.connect(self.db_path)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM slots').fetchone()[0], len(DEMO_SLOTS))
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM appointments').fetchone()[0], 1)
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM history').fetchone()[0], 1)

        slots_after = self.client.get('/api/experts/1/slots').get_json()
        self.assertNotIn(booked_slot_id, [s['id'] for s in slots_after])

        lookup = self.client.get(f'/api/appointments/{code}')
        self.assertEqual(lookup.status_code, 200)
        self.assertEqual(lookup.get_json()['slot_id'], booked_slot_id)

    def test_get_experts_and_slots_contract_vn_timezone_and_404_edges(self):
        res = self.client.get('/api/experts')
        self.assertEqual(res.status_code, 200)
        experts = res.get_json()
        self.assertEqual(len(experts), len(DEMO_EXPERTS))
        self.assertEqual([e['id'] for e in experts], sorted(e['id'] for e in experts))
        for expert in experts:
            self.assertEqual(set(expert.keys()), {'id', 'name', 'specialty'})

        specialties = ' '.join(e['specialty'] for e in experts)
        for expected in ('Tim mạch', 'Tiểu đường', 'Gan', 'Thận'):
            self.assertIn(expected, specialties)

        # At least one demo expert has open slots with ISO 8601 +07:00, and at least one has 0 open slots
        counts = {}
        for expert in experts:
            slot_res = self.client.get(f"/api/experts/{expert['id']}/slots")
            self.assertEqual(slot_res.status_code, 200)
            slots = slot_res.get_json()
            counts[expert['id']] = len(slots)
            for slot in slots:
                self.assertEqual(set(slot.keys()), {'id', 'starts_at'})
                self.assertRegex(slot['starts_at'], ISO_VN_RE)
            self.assertEqual([s['starts_at'] for s in slots], sorted(s['starts_at'] for s in slots))

        self.assertTrue(any(c > 0 for c in counts.values()))
        self.assertTrue(any(c == 0 for c in counts.values()), 'Expected at least one demo expert with 0 open slots')

        # Invalid or missing expert IDs return JSON 404
        for bad_id in ('9999', '0', '-1', 'abc', '01', str(10 ** 25)):
            with self.subTest(bad_id=bad_id):
                bad_res = self.client.get(f'/api/experts/{bad_id}/slots')
                self.assertEqual(bad_res.status_code, 404)
                self.assertIn('expert_id', bad_res.get_json()['errors'])

    def test_post_appointments_strict_payload_validation(self):
        # Non-JSON and malformed bodies
        for raw, content_type in (
            ('slot_id=1', 'text/plain'),
            ('{bad json', 'application/json'),
            ('', 'application/json'),
            ('[1]', 'application/json'),
            ('"1"', 'application/json'),
            ('123', 'application/json'),
            ('null', 'application/json'),
        ):
            with self.subTest(raw=raw, content_type=content_type):
                res = self.client.post('/api/appointments', data=raw, content_type=content_type)
                self.assertEqual(res.status_code, 400)
                self.assertIn('body', res.get_json()['errors'])

        # Invalid slot_id values and disallowed personal/health extra fields
        bad_payloads = [
            ({}, 'slot_id'),
            ({'slot_id': None}, 'slot_id'),
            ({'slot_id': True}, 'slot_id'),
            ({'slot_id': False}, 'slot_id'),
            ({'slot_id': '1'}, 'slot_id'),
            ({'slot_id': 1.0}, 'slot_id'),
            ({'slot_id': 1.5}, 'slot_id'),
            ({'slot_id': 0}, 'slot_id'),
            ({'slot_id': -3}, 'slot_id'),
            ({'slot_id': [1]}, 'slot_id'),
            ({'slot_id': 1, 'patient_name': 'Nguyen Van A'}, 'body.patient_name'),
            ({'slot_id': 1, 'phone': '0900123456'}, 'body.phone'),
            ({'slot_id': 1, 'email': 'a@example.com'}, 'body.email'),
            ({'slot_id': 1, 'glucose': 120}, 'body.glucose'),
            ({'slot_id': 1, 'notes': 'private'}, 'body.notes'),
        ]
        for payload, expected_error_key in bad_payloads:
            with self.subTest(payload=payload):
                res = self.client.post('/api/appointments', json=payload)
                self.assertEqual(res.status_code, 400)
                self.assertIn(expected_error_key, res.get_json()['errors'])

        with closing(sqlite3.connect(self.db_path)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM appointments').fetchone()[0], 0)

    def test_booking_lifecycle_404_201_409_lookup_and_exhausting_expert_slots(self):
        # Missing slot IDs (including > int64 max) return 404
        for missing_slot in (99999, 10 ** 25):
            res = self.client.post('/api/appointments', json={'slot_id': missing_slot})
            self.assertEqual(res.status_code, 404)
            self.assertIn('slot_id', res.get_json()['errors'])

        # Book all slots of expert 3 one by one
        slots = self.client.get('/api/experts/3/slots').get_json()
        self.assertGreaterEqual(len(slots), 2)
        seen_codes = set()
        for slot in slots:
            created = self.client.post('/api/appointments', json={'slot_id': slot['id']})
            self.assertEqual(created.status_code, 201)
            body = created.get_json()
            self.assertRegex(body['code'], r'^LH-[A-Z2-9]{8}$')
            self.assertNotIn(body['code'], seen_codes)
            seen_codes.add(body['code'])
            self.assertEqual(body['slot_id'], slot['id'])
            self.assertEqual(body['expert_id'], 3)
            self.assertEqual(body['starts_at'], slot['starts_at'])
            self.assertRegex(body['created_at'], ISO_VN_RE)
            self.assertTrue(body['expert_name'])
            self.assertTrue(body['specialty'])

            # Double booking returns 409
            dup = self.client.post('/api/appointments', json={'slot_id': slot['id']})
            self.assertEqual(dup.status_code, 409)
            self.assertIn('slot_id', dup.get_json()['errors'])

            # Lookup exact and lowercase code returns 200
            for candidate in (body['code'], body['code'].lower()):
                found = self.client.get(f'/api/appointments/{candidate}')
                self.assertEqual(found.status_code, 200)
                self.assertEqual(found.get_json(), body)

        # After all slots are booked, expert 3 returns empty slot list
        empty_res = self.client.get('/api/experts/3/slots')
        self.assertEqual(empty_res.status_code, 200)
        self.assertEqual(empty_res.get_json(), [])

        # Unknown, whitespace, and slash-containing codes return JSON 404
        for unknown in ('LH-NOPE0000', '   ', 'LH/INVALID'):
            miss = self.client.get(f'/api/appointments/{unknown}')
            self.assertEqual(miss.status_code, 404)
            self.assertIn('code', miss.get_json()['errors'])

    def test_booking_retries_code_generation_on_rare_code_collision(self):
        slots = self.client.get('/api/experts/4/slots').get_json()
        first = self.client.post('/api/appointments', json={'slot_id': slots[0]['id']})
        self.assertEqual(first.status_code, 201)
        existing_code = first.get_json()['code']

        with patch('medical_expert.web.appointments._generate_code', side_effect=[existing_code, 'LH-RETRY234']):
            second = self.client.post('/api/appointments', json={'slot_id': slots[1]['id']})
        self.assertEqual(second.status_code, 201)
        self.assertEqual(second.get_json()['code'], 'LH-RETRY234')

    def test_true_concurrent_booking_race_two_and_six_connections(self):
        slots = self.client.get('/api/experts/1/slots').get_json()
        self.assertGreaterEqual(len(slots), 2)

        for thread_count, slot in ((2, slots[0]), (6, slots[1])):
            with self.subTest(threads=thread_count, slot_id=slot['id']):
                barrier = threading.Barrier(thread_count)
                results = []
                lock = threading.Lock()

                def worker():
                    client = self.module.app.test_client()
                    barrier.wait(timeout=5)
                    response = client.post('/api/appointments', json={'slot_id': slot['id']})
                    with lock:
                        results.append((response.status_code, response.get_json()))

                threads = [threading.Thread(target=worker) for _ in range(thread_count)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=10)
                    self.assertFalse(thread.is_alive())

                statuses = sorted(status for status, _ in results)
                self.assertEqual(statuses, [201] + [409] * (thread_count - 1))

                winner_payload = next(payload for status, payload in results if status == 201)
                with closing(sqlite3.connect(self.db_path)) as conn:
                    rows = conn.execute(
                        'SELECT code, slot_id FROM appointments WHERE slot_id = ?',
                        (slot['id'],),
                    ).fetchall()
                self.assertEqual(rows, [(winner_payload['code'], slot['id'])])

                remaining = self.client.get('/api/experts/1/slots').get_json()
                self.assertNotIn(slot['id'], [item['id'] for item in remaining])

                lookup = self.client.get(f"/api/appointments/{winner_payload['code']}")
                self.assertEqual(lookup.status_code, 200)
                self.assertEqual(lookup.get_json()['slot_id'], slot['id'])

    def test_restart_persistence_in_fresh_subprocess_preserves_appointments_and_history(self):
        # 1. Create a diagnosis history entry AND book an appointment on temp DB
        diag = self.client.post('/api/diagnose', json={
            'disease': 'diabetes',
            'inputs': {'glucose': 90, 'bmi': 26, 'age': 45},
        })
        self.assertEqual(diag.status_code, 200)

        slots_before = self.client.get('/api/experts/2/slots').get_json()
        booked_slot = slots_before[0]
        created = self.client.post('/api/appointments', json={'slot_id': booked_slot['id']})
        self.assertEqual(created.status_code, 201)
        booked = created.get_json()

        # 2. Simulate full app restart in a brand-new Python process pointing at the same temp DB
        restart_script = """
import json, sys
from medical_expert.web import app as web_app

client = web_app.app.test_client()
code = sys.argv[1]
expert_id = int(sys.argv[2])

out = {
    'lookup_status': None,
    'lookup_body': None,
    'slots_status': None,
    'slots_ids': [],
    'experts_count': len(client.get('/api/experts').get_json()),
    'history_rows': client.get('/api/history').get_json(),
}
lookup = client.get(f'/api/appointments/{code}')
out['lookup_status'] = lookup.status_code
out['lookup_body'] = lookup.get_json()

slots = client.get(f'/api/experts/{expert_id}/slots')
out['slots_status'] = slots.status_code
out['slots_ids'] = [s['id'] for s in slots.get_json()]

print(json.dumps(out))
"""
        env = dict(os.environ, MEDICAL_HISTORY_DB=str(self.db_path))
        proc = subprocess.run(
            [sys.executable, '-B', '-c', restart_script, booked['code'], str(booked['expert_id'])],
            cwd=str(ROOT),
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        restarted = json.loads(proc.stdout)

        self.assertEqual(restarted['lookup_status'], 200)
        self.assertEqual(restarted['lookup_body'], booked)
        self.assertEqual(restarted['slots_status'], 200)
        self.assertNotIn(booked_slot['id'], restarted['slots_ids'])
        self.assertEqual(restarted['experts_count'], len(DEMO_EXPERTS))
        self.assertEqual(len(restarted['history_rows']), 1)
        self.assertEqual(restarted['history_rows'][0][1], 'diabetes')

    def test_multiprocess_concurrent_booking_race_and_v1_db_upgrade(self):
        # 1. Start from a V1-style SQLite DB that only has a pre-existing history row
        with TemporaryDirectory() as upgrade_dir:
            v1_db = Path(upgrade_dir) / 'v1_upgrade.db'
            with closing(sqlite3.connect(v1_db)) as conn, conn:
                conn.execute(
                    '''CREATE TABLE history
                       (id INTEGER PRIMARY KEY AUTOINCREMENT, disease TEXT, features TEXT,
                        ml_prob REAL, risk_level TEXT, advice TEXT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)'''
                )
                conn.execute(
                    "INSERT INTO history (disease, features, ml_prob, risk_level, advice) "
                    "VALUES ('heart', '{\"age\": 60}', 0.55, 'MEDIUM', 'v1-row')"
                )

            upgrade_script = """
import json
from medical_expert.web import app as web_app
c = web_app.app.test_client()
print(json.dumps({
    'history': c.get('/api/history').get_json(),
    'experts': len(c.get('/api/experts').get_json()),
    'slot1': c.get('/api/experts/1/slots').get_json()[0]['id'],
}))
"""
            env = dict(os.environ, MEDICAL_HISTORY_DB=str(v1_db))
            up = subprocess.run(
                [sys.executable, '-B', '-c', upgrade_script],
                cwd=str(ROOT),
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            upgraded = json.loads(up.stdout)
            self.assertEqual(len(upgraded['history']), 1)
            self.assertEqual(upgraded['history'][0][5], 'v1-row')
            self.assertEqual(upgraded['experts'], len(DEMO_EXPERTS))
            target_slot_id = upgraded['slot1']

            # 2. Race 4 independent OS processes against the same slot_id on the same SQLite DB
            race_script = """
import json, sys, time
from medical_expert.web import app as web_app
start_at = float(sys.argv[1])
slot_id = int(sys.argv[2])
c = web_app.app.test_client()
while time.time() < start_at:
    time.sleep(0.0005)
res = c.post('/api/appointments', json={'slot_id': slot_id})
print(json.dumps({'status': res.status_code, 'body': res.get_json()}))
"""
            start_at = time.time() + 0.45
            procs = [
                subprocess.Popen(
                    [sys.executable, '-B', '-c', race_script, str(start_at), str(target_slot_id)],
                    cwd=str(ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for _ in range(4)
            ]
            results = []
            for proc in procs:
                stdout, stderr = proc.communicate(timeout=15)
                self.assertEqual(proc.returncode, 0, stderr)
                results.append(json.loads(stdout))

            statuses = sorted(item['status'] for item in results)
            self.assertEqual(statuses, [201, 409, 409, 409])
            winner = next(item['body'] for item in results if item['status'] == 201)
            with closing(sqlite3.connect(v1_db)) as conn:
                rows = conn.execute(
                    'SELECT code, slot_id FROM appointments WHERE slot_id = ?',
                    (target_slot_id,),
                ).fetchall()
                history_cnt = conn.execute('SELECT COUNT(*) FROM history').fetchone()[0]
            self.assertEqual(rows, [(winner['code'], target_slot_id)])
            self.assertEqual(history_cnt, 1)


@unittest.skipUnless(shutil.which('node'), 'node is not installed')
class V2AppointmentsClientScriptTests(unittest.TestCase):
    def test_booking_ui_flow_empty_slot_review_confirm_409_reload_and_lookup_under_utc_tz(self):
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
        textContent: '', className: classes.join(' '), focused: 0,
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
        closest(selector) {
            let cur = this;
            while (cur) {
                if (selector === '.view-nav' && cur.classList.contains('view-nav')) return cur;
                if (selector === '.view-section' && cur.classList.contains('view-section')) return cur;
                cur = cur.parent;
            }
            return null;
        },
    };
    return node;
}

function textOf(node) {
    if (!node) return '';
    if (typeof node === 'string') return node;
    return [node.textContent, ...(node.children || []).map(textOf)].filter(Boolean).join(' ');
}

function findNode(node, pred) {
    if (!node || typeof node === 'string') return null;
    if (pred(node)) return node;
    for (const c of node.children || []) {
        const hit = findNode(c, pred);
        if (hit) return hit;
    }
    return null;
}

const byIdMap = {};
const reg = node => { if (node.id) byIdMap[node.id] = node; return node; };

const viewNav = reg(makeNode('nav', {classes: ['view-nav']}));
const navLinks = {};
for (const view of ['home', 'knowledge', 'workspace', 'models', 'experts', 'history']) {
    const a = makeNode('a', {attrs: {href: '#' + view}, dataset: {viewLink: view}, parent: viewNav});
    viewNav.append(a);
    navLinks[view] = a;
}
const homeExpertsBtn = reg(makeNode('a', {id: 'homeExpertsBtn', attrs: {href: '#experts'}, dataset: {viewLink: 'experts'}}));
const sections = {};
for (const [view, titleId] of [
    ['home', 'homeTitle'], ['knowledge', 'knowledgeTitle'], ['workspace', 'workspaceTitle'],
    ['models', 'modelsTitle'], ['experts', 'expertsTitle'], ['history', 'historyTitle'],
]) {
    sections[view] = reg(makeNode('section', {id: view, classes: ['view-section'], dataset: {view}}));
    reg(makeNode('h2', {id: titleId}));
}
for (const id of [
    'datasetContext', 'diseaseTabs', 'presetList', 'activePresetName', 'groupName', 'outputDataset',
    'modelDataset', 'inputInfoDataset', 'techDetails', 'emptyState', 'waitNodeInputs', 'waitNodeModel',
    'waitNodeRules', 'waitRulePreview', 'waitInputChips', 'loading', 'resultSection', 'staleNotice',
    'diagnosisErrors', 'toastNotice', 'formErrorAnnouncer', 'modelStatus', 'modelTable', 'modelChart',
    'treeSection', 'treeRules', 'treeCards', 'activeModelBrief', 'modelCountBadge', 'historyBody',
    'historyCountBadge', 'expertsStatus', 'expertList', 'selectedExpertMeta', 'expertSlotList',
    'bookingConflictNotice', 'bookingReviewBox', 'reviewExpertName', 'reviewExpertSpecialty',
    'reviewSlotTime', 'reviewSlotIso', 'confirmBookingBtn', 'cancelBookingBtn', 'bookingResultPanel',
    'refreshExpertsBtn', 'appointmentLookupForm', 'lookupCodeInput', 'lookupSubmitBtn',
    'lookupCodeError', 'appointmentLookupResult', 'diagnosisForm',
]) {
    reg(makeNode('div', {id}));
}
byIdMap.bookingReviewBox.hidden = true;
byIdMap.bookingConflictNotice.hidden = true;
byIdMap.lookupCodeError.hidden = true;
byIdMap.lookupCodeInput.setAttribute('aria-invalid', 'false');

const windowObj = {
    location: {hash: ''},
    history: {pushState(_, __, u) { windowObj.location.hash = u; }, replaceState(_, __, u) { windowObj.location.hash = u; }},
    scrollTo() {},
    matchMedia() { return {matches: false}; },
    addEventListener() {},
};
const documentObj = {
    title: '',
    getElementById: id => byIdMap[id] || null,
    createElement: tag => makeNode(tag),
    querySelector: () => null,
    querySelectorAll(sel) {
        if (sel === '.view-section') return Object.values(sections);
        if (sel === '[data-view-link]') return [...Object.values(navLinks), homeExpertsBtn];
        return [];
    },
    addEventListener() {},
};

const context = vm.createContext({
    window: windowObj,
    document: documentObj,
    setTimeout,
    clearTimeout,
    Intl,
});
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);

// Mock backend state with 2 experts: #1 has 2 slots, #5 has 0 slots
const experts = [
    {id: 1, name: 'BS. Nguyễn Minh Khang', specialty: 'Tim mạch'},
    {id: 5, name: 'TS. BS. Đặng Thảo Vy', specialty: 'Nội tổng quát · Đọc phiếu khám'},
];
let slotsByExpert = {
    1: [
        {id: 101, starts_at: '2026-12-01T08:30:00+07:00'},
        {id: 102, starts_at: '2026-12-01T14:30:00+07:00'},
    ],
    5: [],
};
const appointmentsByCode = {};
const calls = [];
let forceConflictSlotId = null;

context.fetchJson = async (url, options = {}) => {
    calls.push({url, method: options.method || 'GET', body: options.body || null});
    if (url === '/api/experts') return experts;
    const slotMatch = url.match(/^\/api\/experts\/(\d+)\/slots$/);
    if (slotMatch) return [...(slotsByExpert[Number(slotMatch[1])] || [])];
    if (url === '/api/appointments' && options.method === 'POST') {
        const parsed = JSON.parse(options.body);
        assert.deepEqual(Object.keys(parsed), ['slot_id']);
        if (parsed.slot_id === forceConflictSlotId) {
            // Simulate concurrent booking took this slot right before our request
            slotsByExpert[1] = slotsByExpert[1].filter(s => s.id !== parsed.slot_id);
            const err = new Error('Conflict');
            err.status = 409;
            err.fields = {slot_id: 'Khung giờ này vừa có người đặt.'};
            throw err;
        }
        const slot = slotsByExpert[1].find(s => s.id === parsed.slot_id);
        slotsByExpert[1] = slotsByExpert[1].filter(s => s.id !== parsed.slot_id);
        const appt = {
            code: 'LH-TEST8899',
            slot_id: slot.id,
            expert_id: 1,
            expert_name: experts[0].name,
            specialty: experts[0].specialty,
            starts_at: slot.starts_at,
            created_at: '2026-11-27T09:00:00+07:00',
        };
        appointmentsByCode[appt.code] = appt;
        return appt;
    }
    const lookupMatch = url.match(/^\/api\/appointments\/(.+)$/);
    if (lookupMatch) {
        const code = decodeURIComponent(lookupMatch[1]).toUpperCase();
        if (!appointmentsByCode[code]) {
            const err = new Error('Not found');
            err.status = 404;
            err.fields = {code: 'Không tìm thấy lịch hẹn với mã đã nhập.'};
            throw err;
        }
        return appointmentsByCode[code];
    }
    throw new Error('Unexpected fetch: ' + url);
};

(async () => {
    // 1. Verify Vietnam UTC+7 formatting (including midnight h23 00:30) works accurately even when process TZ=UTC
    const formatted = context.formatVietnamSlotTime('2026-12-01T08:30:00+07:00');
    assert.equal(formatted.timeLabel, '08:30');
    assert.match(formatted.fullLabel, /08:30.*01\/12\/2026.*UTC\+7/);
    const midnight = context.formatVietnamSlotTime('2026-12-01T00:30:00+07:00');
    assert.equal(midnight.timeLabel, '00:30');

    context.initBookingUI();
    context.initNavigation();

    // 2. Navigate from Homepage CTA directly to #experts and load experts
    homeExpertsBtn.dispatch('click');
    await new Promise(r => setTimeout(r, 10));
    assert.equal(sections.experts.hidden, false);
    assert.equal(byIdMap.expertList.children.length, 2);

    // 3. Select empty-slot expert #5 -> renders clear empty-slot UI state
    byIdMap.expertList.children[1].dispatch('click');
    await new Promise(r => setTimeout(r, 10));
    assert.match(textOf(byIdMap.expertSlotList), /Hiện chưa có khung giờ trống/);

    // 4. Select expert #1 -> loads 2 open slots formatted in UTC+7
    byIdMap.expertList.children[0].dispatch('click');
    await new Promise(r => setTimeout(r, 10));
    assert.equal(byIdMap.expertSlotList.children.length, 2);
    assert.match(textOf(byIdMap.expertSlotList.children[0]), /08:30.*UTC\+7/);

    // 5. Select slot 101 -> shows review/confirm box WITHOUT posting yet and hides contradictory initial placeholder
    const slot101Btn = byIdMap.expertSlotList.children[0];
    slot101Btn.dispatch('click');
    assert.equal(byIdMap.bookingReviewBox.hidden, false);
    assert.equal(byIdMap.bookingResultPanel.hidden, true);
    assert.equal(byIdMap.reviewExpertName.textContent, 'BS. Nguyễn Minh Khang');
    assert.match(byIdMap.reviewSlotTime.textContent, /08:30.*UTC\+7/);
    assert.equal(calls.filter(c => c.method === 'POST').length, 0);

    // 6. Cancel selection -> hides review box WITHOUT posting, restores placeholder, and returns focus to slot 101 button
    const slotFocusBeforeCancel = slot101Btn.focused;
    byIdMap.cancelBookingBtn.dispatch('click');
    assert.equal(byIdMap.bookingReviewBox.hidden, true);
    assert.equal(byIdMap.bookingResultPanel.hidden, false);
    assert.equal(slot101Btn.focused, slotFocusBeforeCancel + 1);
    assert.equal(calls.filter(c => c.method === 'POST').length, 0);

    // 7. Re-select slot 101 & click Confirm -> 201 displays code, focuses result panel, and reloads open slots so slot 101 disappears
    const resultFocusBeforeConfirm = byIdMap.bookingResultPanel.focused;
    byIdMap.expertSlotList.children[0].dispatch('click');
    byIdMap.confirmBookingBtn.dispatch('click');
    await new Promise(r => setTimeout(r, 20));
    assert.equal(calls.filter(c => c.method === 'POST').length, 1);
    assert.equal(byIdMap.bookingReviewBox.hidden, true);
    assert.equal(byIdMap.bookingResultPanel.hidden, false);
    assert.equal(byIdMap.bookingResultPanel.focused, resultFocusBeforeConfirm + 1);
    const codeNode = findNode(byIdMap.bookingResultPanel, n => n.id === 'bookingCodeValue');
    assert.ok(codeNode);
    assert.equal(codeNode.textContent, 'LH-TEST8899');
    // Copy button carries visually-hidden code to disambiguate accessible name when multiple cards appear
    const bookingCopyBtn = findNode(byIdMap.bookingResultPanel, n => n.getAttribute('command') === '--copy');
    assert.ok(bookingCopyBtn);
    assert.match(textOf(bookingCopyBtn), /Sao chép mã.*LH-TEST8899/);
    // Booked slot 101 must be gone; only slot 102 remains
    assert.equal(byIdMap.expertSlotList.children.length, 1);
    assert.equal(byIdMap.expertSlotList.children[0].dataset.slotId, '102');

    // 8. Simulate 409 conflict on slot 102 -> displays conflict alert, focuses alert, keeps confirmed card visible, & auto-reloads slots to empty state
    forceConflictSlotId = 102;
    byIdMap.expertSlotList.children[0].dispatch('click');
    assert.equal(byIdMap.bookingReviewBox.hidden, false);
    assert.equal(byIdMap.bookingResultPanel.hidden, false);
    const slotFetchesBefore409 = calls.filter(c => c.url === '/api/experts/1/slots').length;
    const conflictFocusBefore409 = byIdMap.bookingConflictNotice.focused;
    byIdMap.confirmBookingBtn.dispatch('click');
    await new Promise(r => setTimeout(r, 20));
    assert.equal(byIdMap.bookingReviewBox.hidden, true);
    assert.equal(byIdMap.bookingConflictNotice.hidden, false);
    assert.equal(byIdMap.bookingConflictNotice.focused, conflictFocusBefore409 + 1);
    assert.match(textOf(byIdMap.bookingConflictNotice), /409/);
    assert.equal(calls.filter(c => c.url === '/api/experts/1/slots').length, slotFetchesBefore409 + 1);
    assert.match(textOf(byIdMap.expertSlotList), /Hiện chưa có khung giờ trống/);

    // 9. Lookup form: empty input and dot-segments ('.', '..') show error WITHOUT issuing any fetch (prevents /api/ URL escape)
    for (const blocked of ['   ', '.', '..']) {
        const callsBefore = calls.length;
        byIdMap.lookupCodeInput.value = blocked;
        byIdMap.appointmentLookupForm.dispatch('submit');
        assert.equal(calls.length, callsBefore, 'Must not fetch for ' + JSON.stringify(blocked));
        assert.equal(byIdMap.lookupCodeInput.getAttribute('aria-invalid'), 'true');
        assert.equal(byIdMap.lookupCodeInput.getAttribute('aria-describedby'), 'lookupCodeError');
        assert.equal(byIdMap.lookupCodeError.hidden, false);
    }

    // Typing clears inline error
    byIdMap.lookupCodeInput.dispatch('input');
    assert.equal(byIdMap.lookupCodeInput.getAttribute('aria-invalid'), 'false');
    assert.equal(byIdMap.lookupCodeError.hidden, true);

    // 10. Lookup valid code -> renders confirmation details and settles aria-busy="false"
    byIdMap.lookupCodeInput.value = 'lh-test8899';
    byIdMap.appointmentLookupForm.dispatch('submit');
    await new Promise(r => setTimeout(r, 20));
    assert.equal(byIdMap.lookupCodeInput.getAttribute('aria-invalid'), 'false');
    assert.equal(byIdMap.appointmentLookupResult.getAttribute('aria-busy'), 'false');
    assert.match(textOf(byIdMap.appointmentLookupResult), /LH-TEST8899.*BS\. Nguyễn Minh Khang.*08:30/);

    // 11. Lookup invalid code (404) -> renders not-found notice and sets aria-invalid="true"
    byIdMap.lookupCodeInput.value = 'LH-UNKNOWN1';
    byIdMap.appointmentLookupForm.dispatch('submit');
    await new Promise(r => setTimeout(r, 20));
    assert.equal(byIdMap.lookupCodeInput.getAttribute('aria-invalid'), 'true');
    assert.equal(byIdMap.lookupCodeError.hidden, false);
    assert.match(textOf(byIdMap.appointmentLookupResult), /Không tìm thấy mã hẹn LH-UNKNOWN1/);
})().catch(err => { console.error(err); process.exitCode = 1; });
"""
        env = dict(os.environ, TZ='UTC')
        result = subprocess.run(
            ['node', '-e', harness, str(WORKSPACE_JS)],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, '')

    def test_booking_ui_guards_inflight_mutations_and_refresh_error_or_removed_expert(self):
        harness = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function makeNode(tag, {id = '', dataset = {}} = {}) {
    const listeners = {};
    return {
        tag, id, dataset: {...dataset}, attrs: {}, children: [],
        hidden: false, disabled: false, textContent: '', value: '', className: '', focused: 0,
        classList: {add(){}, remove(){}, toggle(){}, contains(){return false;}},
        setAttribute(k, v){ this.attrs[k] = String(v); },
        getAttribute(k){ return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; },
        removeAttribute(k){ delete this.attrs[k]; },
        hasAttribute(k){ return Object.prototype.hasOwnProperty.call(this.attrs, k); },
        addEventListener(t, fn){ (listeners[t] ||= []).push(fn); },
        dispatch(t, ev = {}){ ev.preventDefault = ev.preventDefault || (()=>{}); for (const fn of listeners[t] || []) fn(ev); },
        append(...xs){ this.children.push(...xs); },
        replaceChildren(...xs){ this.children = [...xs]; },
        focus(){ this.focused++; },
    };
}

const byIdMap = {};
for (const id of [
    'expertsTitle', 'expertsStatus', 'expertList', 'selectedExpertMeta', 'expertSlotList',
    'bookingConflictNotice', 'bookingReviewBox', 'reviewExpertName', 'reviewExpertSpecialty',
    'reviewSlotTime', 'reviewSlotIso', 'confirmBookingBtn', 'cancelBookingBtn', 'bookingResultPanel',
    'refreshExpertsBtn', 'appointmentLookupForm', 'lookupCodeInput', 'lookupSubmitBtn',
    'lookupCodeError', 'appointmentLookupResult', 'toastNotice',
]) {
    byIdMap[id] = makeNode('div', {id});
}
byIdMap.bookingReviewBox.hidden = true;
byIdMap.bookingConflictNotice.hidden = true;

const ctx = vm.createContext({
    window: {matchMedia: () => ({matches: false})},
    document: {getElementById: id => byIdMap[id] || null, createElement: tag => makeNode(tag), addEventListener(){}},
    setTimeout: (fn, ms) => (ms > 500 ? 0 : setTimeout(fn, ms)),
    clearTimeout,
    Intl,
});
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), ctx);

let rejectPost;
let failExperts = false;
let expertsList = [{id: 1, name: 'BS. Một', specialty: 'Tim mạch'}, {id: 2, name: 'BS. Hai', specialty: 'Nội tiết'}];
const slotsByExpert = {
    1: [{id: 101, starts_at: '2026-12-01T08:30:00+07:00'}, {id: 102, starts_at: '2026-12-01T10:00:00+07:00'}],
    2: [{id: 201, starts_at: '2026-12-01T09:00:00+07:00'}],
};
let expertSlotFetches = 0;

ctx.fetchJson = async (url, opts = {}) => {
    if (url === '/api/experts') {
        if (failExperts) { const e = new Error('Server error'); e.status = 500; throw e; }
        return expertsList;
    }
    const m = url.match(/^\/api\/experts\/(\d+)\/slots$/);
    if (m) {
        expertSlotFetches++;
        return [...(slotsByExpert[Number(m[1])] || [])];
    }
    if (url === '/api/appointments' && opts.method === 'POST') {
        return new Promise((_, reject) => { rejectPost = reject; });
    }
    throw new Error('Unexpected URL: ' + url);
};

(async () => {
    ctx.initBookingUI();
    await ctx.loadExperts();
    await ctx.selectExpert(1);
    ctx.selectSlot(slotsByExpert[1][0]);

    // 1. Start confirmBooking() and attempt conflicting mutations while POST is in-flight
    const bookingPromise = ctx.confirmBooking();
    assert.equal(byIdMap.confirmBookingBtn.disabled, true);
    assert.equal(byIdMap.cancelBookingBtn.disabled, true);
    assert.equal(byIdMap.refreshExpertsBtn.disabled, true);

    const slotFetchesBeforeBlocked = expertSlotFetches;
    ctx.selectExpert(2);
    ctx.selectSlot(slotsByExpert[1][1]);
    ctx.cancelSlotSelection();
    byIdMap.refreshExpertsBtn.dispatch('click');
    assert.equal(expertSlotFetches, slotFetchesBeforeBlocked);
    assert.equal(byIdMap.reviewExpertName.textContent, 'BS. Một');
    assert.match(byIdMap.reviewSlotTime.textContent, /08:30/);
    assert.equal(byIdMap.bookingReviewBox.hidden, false);

    // Resolve in-flight POST with 409 -> cleanly resets controls & shows conflict
    const err409 = new Error('Conflict');
    err409.status = 409;
    err409.fields = {slot_id: 'Slot 101 taken'};
    rejectPost(err409);
    await bookingPromise;
    assert.equal(byIdMap.confirmBookingBtn.disabled, false);
    assert.equal(byIdMap.cancelBookingBtn.disabled, false);
    assert.equal(byIdMap.refreshExpertsBtn.disabled, false);
    assert.equal(byIdMap.bookingConflictNotice.hidden, false);

    // 2. Manual refresh when /api/experts FAILS must NOT show success toast and DOES clear stale conflict banner
    byIdMap.toastNotice.textContent = '';
    failExperts = true;
    byIdMap.refreshExpertsBtn.dispatch('click');
    await new Promise(r => setTimeout(r, 20));
    assert.equal(byIdMap.toastNotice.textContent, '');
    assert.equal(byIdMap.bookingConflictNotice.hidden, true);

    // 3. Manual refresh when selected expert disappears from catalog resets #expertSlotList & shows success toast
    failExperts = false;
    await ctx.loadExperts({forceRefresh: true});
    await ctx.selectExpert(2);
    assert.equal(byIdMap.expertSlotList.children.length, 1);
    expertsList = [{id: 1, name: 'BS. Một', specialty: 'Tim mạch'}];
    byIdMap.toastNotice.textContent = '';
    byIdMap.refreshExpertsBtn.dispatch('click');
    await new Promise(r => setTimeout(r, 20));
    assert.match(byIdMap.toastNotice.textContent, /Đã làm mới/);
    assert.equal(byIdMap.selectedExpertMeta.hidden, true);
    assert.equal(byIdMap.expertSlotList.children.filter(c => c.dataset?.slotId != null).length, 0);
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
