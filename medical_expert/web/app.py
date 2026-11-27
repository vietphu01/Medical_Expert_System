import json
import os
from contextlib import closing
from math import isfinite
from pathlib import Path
import re

from flask import Flask, render_template, request, jsonify
import sqlite3
from medical_expert.web.appointments import (
    ExpertNotFoundError,
    SlotAlreadyBookedError,
    SlotNotFoundError,
    create_appointment,
    get_appointment_by_code,
    init_appointments_db,
    list_available_slots,
    list_experts,
)
from medical_expert.web.diseases import DISEASES
from medical_expert.expert.rules import RULES, evaluate_rules, rule_schema
from medical_expert.expert.fusion import make_trace
from medical_expert.ml.runtime import NAMES, load_run

app = Flask(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_V2_ARTIFACTS_DIR = REPO_ROOT / 'docs/v2/artifacts'
V2_CHARTS_MANIFEST_NAME = 'v2_charts_manifest.json'
V2_REPRODUCTION_CMD = '.venv/bin/python -B -m scripts.v2_build_charts'

DATASET_BY_DISEASE = {
    'heart': 'cleveland', 'diabetes': 'pima', 'liver': 'ilpd', 'kidney': 'ckd',
}
MODEL_RUN = os.environ.get('MEDICAL_MODEL_RUN', 'results/t06-cv-seed42')
try:
    MODELS = load_run(MODEL_RUN)
    for disease, dataset in DATASET_BY_DISEASE.items():
        if dataset in MODELS and set(MODELS[dataset].feature_order) != set(DISEASES[disease]['feature_names']):
            raise ValueError(f'feature schema mismatch for {dataset}')
except (ValueError, OSError) as error:
    app.logger.warning('Model run unavailable: %s', error)
    MODELS = {}


def unavailable():
    return jsonify(errors={'model': 'Mô hình chưa sẵn sàng. Hãy huấn luyện hoặc cấu hình MEDICAL_MODEL_RUN hợp lệ.'}), 503

# ===== DATABASE & V2 ARTIFACTS =====
app.config['DATABASE'] = os.environ.get('MEDICAL_HISTORY_DB', 'medical_history.db')
app.config['V2_ARTIFACTS_DIR'] = os.environ.get('MEDICAL_V2_ARTIFACTS_DIR', str(DEFAULT_V2_ARTIFACTS_DIR))


def load_v2_experiments():
    manifest_path = Path(app.config['V2_ARTIFACTS_DIR']) / V2_CHARTS_MANIFEST_NAME
    fallback = {
        'available': False,
        'task': 'V2-05',
        'mode': 'missing',
        'reproduction_command': V2_REPRODUCTION_CMD,
        'libraries': {},
        'figures': [],
        'figures_by_id': {},
        'train_data_reference': {
            'status': 'missing',
            'labels_csv': None,
            'missing_csv': None,
            'labels': [],
            'missing': [],
        },
    }
    if not manifest_path.exists():
        return fallback
    try:
        data = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        app.logger.warning('V2 charts manifest unavailable: %s', error)
        return fallback
    if not isinstance(data, dict):
        return fallback
    figures = [fig for fig in data.get('figures', []) if isinstance(fig, dict)] if isinstance(data.get('figures'), list) else []
    data['available'] = True
    data['figures'] = figures
    data['figures_by_id'] = {
        fig['id']: fig for fig in figures if isinstance(fig.get('id'), str) and fig['id']
    }
    if not isinstance(data.get('reproduction_command'), str) or not data['reproduction_command'].strip():
        data['reproduction_command'] = V2_REPRODUCTION_CMD
    if not isinstance(data.get('libraries'), dict):
        data['libraries'] = {}
    if not isinstance(data.get('train_data_reference'), dict):
        data['train_data_reference'] = dict(fallback['train_data_reference'])
    return data


def init_db():
    with closing(sqlite3.connect(app.config['DATABASE'], timeout=10.0)) as conn, conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS history
            (id INTEGER PRIMARY KEY AUTOINCREMENT, disease TEXT, features TEXT,
             ml_prob REAL, risk_level TEXT, advice TEXT, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    init_appointments_db(app.config['DATABASE'])

init_db()

# ===== API =====
@app.route('/')
def home():
    return render_template('index.html', v2_experiments=load_v2_experiments())


@app.route('/api/experiments/v2')
def api_v2_experiments():
    data = load_v2_experiments()
    if not data.get('available'):
        return jsonify(errors={'experiments': 'Chưa có manifest đồ thị V2. Hãy chạy scripts.v2_build_charts.'}), 404
    return jsonify({k: v for k, v in data.items() if k != 'figures_by_id'})

@app.route('/api/diseases')
def list_diseases():
    catalog = {}
    for key, disease in DISEASES.items():
        dataset = DATASET_BY_DISEASE[key]
        catalog[key] = {k: v for k, v in disease.items() if k in ('name', 'icon', 'fields', 'symptoms')}
        catalog[key].update(
            dataset=dataset,
            has_target_rules=any(rule['target'] == dataset for rule in RULES[dataset]),
            **rule_schema(dataset),
        )
    return jsonify(catalog)

@app.route('/api/model_stats/<dkey>')
def model_stats(dkey):
    if dkey not in DISEASES:
        return jsonify(errors={'disease': 'Nhóm bệnh không được hỗ trợ.'}), 404
    model = MODELS.get(DATASET_BY_DISEASE[dkey])
    if model is None:
        return unavailable()
    return jsonify({
        "stats": model.stats,
        "tree_rules": model.tree_rules,
        "selected_model": model.variant,
        "selected_model_name": NAMES.get(model.variant, model.variant),
        "evaluation": "train_cv",
    })

def validate_diagnosis_fields(data, disease):
    errors = {
        f'body.{key}': f'Trường {key} không được hỗ trợ.'
        for key in data.keys() - {'disease', 'inputs', 'extra_facts'}
    }
    values = data.get('inputs')
    inputs = {}
    if not isinstance(values, dict):
        errors['inputs'] = 'Cần gửi các chỉ số trong một đối tượng JSON.'
    else:
        fields = {field['key']: field for field in disease['fields']}
        for key in values.keys() - fields.keys():
            errors[f'inputs.{key}'] = f'Chỉ số {key} không được hỗ trợ cho nhóm bệnh này.'

        for key, field in fields.items():
            path = f'inputs.{key}'
            label = field['label']
            value = values.get(key)
            if key not in values or (isinstance(value, str) and not value.strip()):
                errors[path] = f'Vui lòng nhập {label}.'
                continue
            if value is None:
                inputs[key] = None
                continue
            if type(value) not in (int, float, str):
                errors[path] = f'{label} phải là số.'
                continue
            try:
                number = float(value)
            except (ValueError, OverflowError):
                errors[path] = f'{label} phải là số hữu hạn.'
                continue
            minimum, maximum = field['min'], field['max']
            if not isfinite(number):
                errors[path] = f'{label} phải là số hữu hạn.'
            elif not minimum <= number <= maximum:
                errors[path] = f'{label} phải nằm trong khoảng {minimum} đến {maximum}.'
            elif key == 'age' and not number.is_integer():
                errors[path] = f'{label} phải là số nguyên.'
            else:
                inputs[key] = number

    symptoms = data.get('extra_facts', {})
    if not isinstance(symptoms, dict):
        errors['extra_facts'] = 'Cần gửi các triệu chứng trong một đối tượng JSON.'
    else:
        allowed = disease.get('symptoms', {})
        for key, value in symptoms.items():
            path = f'extra_facts.{key}'
            if key not in allowed:
                errors[path] = f'Triệu chứng {key} không được hỗ trợ cho nhóm bệnh này.'
            elif not isinstance(value, bool):
                errors[path] = f'{allowed[key]} Chọn Có hoặc Không.'

    return inputs, symptoms, errors

@app.route('/api/diagnose', methods=['POST'])
def diagnose():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(errors={'body': 'Cần gửi nội dung là một đối tượng JSON hợp lệ.'}), 400
    dkey = data.get('disease')
    if not isinstance(dkey, str) or dkey not in DISEASES:
        return jsonify(errors={'disease': 'Chọn một nhóm bệnh được hỗ trợ.'}), 400
    dcfg = DISEASES[dkey]

    inputs, symptoms, errors = validate_diagnosis_fields(data, dcfg)
    if errors:
        return jsonify(errors=errors), 400
    model = MODELS.get(DATASET_BY_DISEASE[dkey])
    if model is None:
        return unavailable()
    ml_prob = float(model.score(inputs))

    dataset = DATASET_BY_DISEASE[dkey]
    facts, fired = evaluate_rules(dataset, inputs)
    model_name = NAMES.get(model.variant, model.variant)
    trace = make_trace(dataset, model_name, ml_prob, facts, fired)
    fuzzy_values = {
        fact['key']: round(fact['membership'] * 100, 2)
        for fact in facts if fact['key'] is not None and fact['membership'] is not None
    }
    result_text = []
    for rule in trace['fired_rules']:
        detail = (
            f" (CF gốc {rule['base_cf'] * 100:.1f}% × μ {rule['degree'] * 100:.1f}%)"
            if rule.get('degree') is not None and rule['degree'] < 1.0 else ""
        )
        result_text.append(
            f"{rule['conclusion']} — Điểm hỗ trợ luật: {rule['cf'] * 100:.1f}%{detail} (Luật: {rule['id']})"
        )
    if trace['result']['rule_status'] == 'no_matching_target_rule':
        result_text.append("Không có luật đích nào khớp với dữ kiện đã nhập.")

    combined_score = trace['result']['combined_score']
    risk_level = "HIGH" if combined_score >= 0.7 else "MEDIUM" if combined_score >= 0.5 else "LOW"

    # 6. Lưu lịch sử
    with closing(sqlite3.connect(app.config['DATABASE'], timeout=10.0)) as conn, conn:
        conn.execute(
            "INSERT INTO history (disease, features, ml_prob, risk_level, advice) VALUES (?,?,?,?,?)",
            (dkey, str(inputs), ml_prob, risk_level, " | ".join(result_text)),
        )

    response = {
        'ml_probability': round(ml_prob * 100, 2),
        'ml_model': model_name,
        'fuzzy_values': fuzzy_values,
        'expert_conclusions': result_text,
        'fired_rules': [rule['id'] for rule in fired],
        'trace': trace,
    }
    if symptoms:
        response['ignored_extra_facts'] = sorted(symptoms)
    return jsonify(response)

@app.route('/api/history')
def get_history():
    with closing(sqlite3.connect(app.config['DATABASE'], timeout=10.0)) as conn:
        rows = conn.execute("SELECT * FROM history ORDER BY timestamp DESC, id DESC LIMIT 10").fetchall()
    return jsonify(rows)


def _parse_positive_id(raw_id):
    if not isinstance(raw_id, str) or not re.fullmatch(r'[1-9][0-9]*', raw_id):
        return None
    return int(raw_id)


@app.route('/api/experts')
def api_list_experts():
    return jsonify(list_experts(app.config['DATABASE']))


@app.route('/api/experts/<expert_id>/slots')
def api_list_expert_slots(expert_id):
    parsed_id = _parse_positive_id(expert_id)
    if parsed_id is None:
        return jsonify(errors={'expert_id': 'Không tìm thấy chuyên gia.'}), 404
    try:
        slots = list_available_slots(app.config['DATABASE'], parsed_id)
    except ExpertNotFoundError:
        return jsonify(errors={'expert_id': 'Không tìm thấy chuyên gia.'}), 404
    return jsonify(slots)


@app.route('/api/appointments', methods=['POST'])
def api_create_appointment():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(errors={'body': 'Cần gửi nội dung là một đối tượng JSON hợp lệ.'}), 400

    errors = {
        f'body.{key}': f'Trường {key} không được hỗ trợ cho đặt lịch mẫu.'
        for key in data.keys() - {'slot_id'}
    }
    slot_id = data.get('slot_id')
    if 'slot_id' not in data or slot_id is None:
        errors['slot_id'] = 'Vui lòng gửi mã khung giờ hợp lệ (slot_id).'
    elif type(slot_id) is not int or slot_id <= 0:
        errors['slot_id'] = 'slot_id phải là số nguyên dương.'

    if errors:
        return jsonify(errors=errors), 400

    try:
        appointment = create_appointment(app.config['DATABASE'], slot_id)
    except SlotNotFoundError:
        return jsonify(errors={'slot_id': 'Không tìm thấy khung giờ đã chọn.'}), 404
    except SlotAlreadyBookedError:
        return jsonify(errors={
            'slot_id': 'Khung giờ này vừa có người đặt. Vui lòng chọn khung giờ trống khác.'
        }), 409
    return jsonify(appointment), 201


@app.route('/api/appointments/<path:code>')
def api_get_appointment(code):
    appointment = get_appointment_by_code(app.config['DATABASE'], code)
    if appointment is None:
        return jsonify(errors={'code': 'Không tìm thấy lịch hẹn với mã đã nhập.'}), 404
    return jsonify(appointment)


if __name__ == '__main__':
    app.run(debug=True, port=5000)
