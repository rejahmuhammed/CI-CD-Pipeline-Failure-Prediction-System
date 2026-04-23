"""
CI/CD Pipeline Failure Prediction System — Flask App
Model: CatBoost Classifier only
Run train_model.py first → generates models/catboost_model.cbm
"""

from flask import Flask, render_template, request, jsonify, send_file
import traceback
import pandas as pd
import os
import io
import json
import uuid
from datetime import datetime

app = Flask(__name__)

# ── Prediction history helpers ─────────────────────────────────────────────────
HISTORY_FILE = 'models/prediction_history.json'

def _load_history():
    try:
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []

def _save_history(records):
    os.makedirs('models', exist_ok=True)
    with open(HISTORY_FILE, 'w') as f:
        json.dump(records, f, indent=2)

def _append_history(record):
    records = _load_history()
    records.insert(0, record)        # newest first
    records = records[:200]          # keep last 200
    _save_history(records)

# BUG 2 FIX: wrap CatBoost import in try/except so Flask still starts
# even if catboost is not yet installed
try:
    from catboost import CatBoostClassifier
    _catboost_available = True
except ImportError:
    _catboost_available = False

model   = None
metrics = {}

def load_model():
    global model, metrics

    if not _catboost_available:
        print("[ERROR] catboost package not installed. Run: pip install catboost")
        metrics.update({'accuracy': 0.0, 'precision': 0.0,
                        'recall':   0.0, 'f1_score':  0.0, 'roc_auc': 0.0})
        return

    model_path = 'models/catboost_model.cbm'
    if os.path.exists(model_path):
        m = CatBoostClassifier()
        m.load_model(model_path)
        model = m
        print(f"[INFO] ✅ CatBoost model loaded from {model_path}")
    else:
        print("[WARN] ⚠  Model not found. Run: python train_model.py")

    try:
        mdf = pd.read_csv('models/metrics.csv')
        metrics.update(mdf.iloc[0].to_dict())
    except Exception:
        metrics.update({'accuracy': 0.0, 'precision': 0.0,
                        'recall':   0.0, 'f1_score':  0.0, 'roc_auc': 0.0})

load_model()

# ── Feature definition ─────────────────────────────────────────────────────────
# BUG 1 & 6 FIX: ALL_FEATURES must match the exact column order that the model
# was trained on (derived from dataset column order in generate_dataset.py).
# Training X = df.drop(['failure','timestamp']) preserves this exact order:
#   [0-18]  numerical features
#   [19-22] categorical features  (branch_type … trigger_type)
#   [23-24] day_of_week, hour_of_day
# Using CAT_FEATURES + NUM_FEATURES placed CAT first — 23/25 positions wrong.
CAT_FEATURES = ['branch_type', 'pipeline_stage', 'cloud_provider', 'trigger_type']

ALL_FEATURES = [
    # numerical — indices 0-18 (matches dataset column order)
    'build_duration_sec', 'commit_frequency', 'test_pass_rate', 'code_coverage',
    'error_count', 'warning_count', 'build_queue_time_sec', 'cpu_usage_pct',
    'memory_usage_pct', 'network_latency_ms', 'num_changed_files', 'num_contributors',
    'dependency_updates', 'retry_count', 'test_execution_time_sec', 'infra_cost_estimate',
    'timeout_occurred', 'flaky_test_count', 'artifact_size_mb',
    # categorical — indices 19-22
    'branch_type', 'pipeline_stage', 'cloud_provider', 'trigger_type',
    # temporal — indices 23-24
    'day_of_week', 'hour_of_day',
]

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', metrics=metrics)

@app.route('/predict')
def predict_page():
    return render_template('predict.html')

@app.route('/history')
def history_page():
    return render_template('history.html')

@app.route('/compare')
def compare_page():
    return render_template('compare.html')

@app.route('/dashboard')
def dashboard():
    graphs = []
    graph_dir = os.path.join('static', 'graphs')
    titles = {
        '01': 'EDA Overview — Class & Feature Distribution',
        '02': 'Feature Correlation Heatmap',
        '03': 'Key Feature Distributions by Outcome',
        '04': 'ROC Curve & Precision-Recall Curve',
        '05': 'Confusion Matrix & Performance Metrics',
        '06': 'Feature Importance Analysis',
        '07': 'Learning Curves (Loss & AUC)',
        '08': 'Prediction Probability Analysis',
    }
    if os.path.exists(graph_dir):
        for f in sorted(os.listdir(graph_dir)):
            if f.endswith('.png'):
                graphs.append({
                    'file':  f'graphs/{f}',
                    'title': titles.get(f[:2], f[3:-4].replace('_', ' ').title()),
                })
    return render_template('dashboard.html', graphs=graphs, metrics=metrics)


@app.route('/result')
def result_page():
    """Dedicated result page — data is passed via sessionStorage from predict.html."""
    return render_template('result.html')


@app.route('/api/predict', methods=['POST'])
def api_predict():
    if model is None:
        return jsonify({
            'error': 'CatBoost model not loaded. Run: python train_model.py'
        }), 503

    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON payload received.'}), 400

    try:
        row = {
            # Categorical (passed as plain str — CatBoost handles natively)
            'branch_type':             str(data.get('branch_type',    'feature')),
            'pipeline_stage':          str(data.get('pipeline_stage', 'build')),
            'cloud_provider':          str(data.get('cloud_provider', 'AWS')),
            'trigger_type':            str(data.get('trigger_type',   'push')),
            # Numerical
            'build_duration_sec':      float(data.get('build_duration_sec',     300)),
            'commit_frequency':        float(data.get('commit_frequency',          5)),
            'test_pass_rate':          float(data.get('test_pass_rate',           85)),
            'code_coverage':           float(data.get('code_coverage',            70)),
            'error_count':             float(data.get('error_count',               0)),
            'warning_count':           float(data.get('warning_count',             5)),
            'build_queue_time_sec':    float(data.get('build_queue_time_sec',     30)),
            'cpu_usage_pct':           float(data.get('cpu_usage_pct',            50)),
            'memory_usage_pct':        float(data.get('memory_usage_pct',         55)),
            'network_latency_ms':      float(data.get('network_latency_ms',       50)),
            'num_changed_files':       float(data.get('num_changed_files',        10)),
            'num_contributors':        float(data.get('num_contributors',          3)),
            'dependency_updates':      float(data.get('dependency_updates',        2)),
            'retry_count':             float(data.get('retry_count',               0)),
            'test_execution_time_sec': float(data.get('test_execution_time_sec', 120)),
            'infra_cost_estimate':     float(data.get('infra_cost_estimate',       5)),
            'timeout_occurred':          int(data.get('timeout_occurred',           0)),
            'flaky_test_count':        float(data.get('flaky_test_count',           0)),
            'artifact_size_mb':        float(data.get('artifact_size_mb',         50)),
            'day_of_week':               int(data.get('day_of_week',               0)),
            'hour_of_day':               int(data.get('hour_of_day',              10)),
        }

        # Build DataFrame in exact training column order.
        # BUG 5 FIX: .copy() prevents SettingWithCopyWarning on column reassignment.
        df_input = pd.DataFrame([row])[ALL_FEATURES].copy()
        # Force plain object dtype — pandas StringDtype is incompatible with CatBoost Pool.
        for c in CAT_FEATURES:
            df_input[c] = df_input[c].astype(object)

        prediction  = int(model.predict(df_input)[0])
        probability = float(model.predict_proba(df_input)[0][1])

        risk_level = ('LOW'    if probability < 0.35 else
                      'MEDIUM' if probability < 0.65 else 'HIGH')
        risk_color = ('#00C853' if risk_level == 'LOW'    else
                      '#F6AD55' if risk_level == 'MEDIUM' else '#E53E3E')

        # ── Risk factors ──────────────────────────────────────────────────────
        risk_factors = []
        if row['error_count'] > 5:
            risk_factors.append(f"High error count ({int(row['error_count'])} errors)")
        if row['test_pass_rate'] < 70:
            risk_factors.append(f"Low test pass rate ({row['test_pass_rate']:.1f}%)")
        if row['code_coverage'] < 50:
            risk_factors.append(f"Insufficient code coverage ({row['code_coverage']:.1f}%)")
        if row['cpu_usage_pct'] > 80:
            risk_factors.append(f"High CPU utilization ({row['cpu_usage_pct']:.1f}%)")
        if row['memory_usage_pct'] > 85:
            risk_factors.append(f"High memory usage ({row['memory_usage_pct']:.1f}%)")
        if row['timeout_occurred']:
            risk_factors.append("Timeout event detected in this pipeline run")
        if row['retry_count'] > 1:
            risk_factors.append(f"Multiple retries ({int(row['retry_count'])}×)")
        if row['flaky_test_count'] > 3:
            risk_factors.append(f"Flaky tests detected ({int(row['flaky_test_count'])})")
        if row['network_latency_ms'] > 500:
            risk_factors.append(f"High network latency ({row['network_latency_ms']:.0f} ms)")
        if row['build_duration_sec'] > 1800:
            risk_factors.append(f"Long build time ({int(row['build_duration_sec'])} sec)")
        if row['dependency_updates'] > 10:
            risk_factors.append(f"Many dependency updates ({int(row['dependency_updates'])})")
        if not risk_factors:
            risk_factors.append("All pipeline metrics within healthy thresholds ✓")

        # ── Recommendations ───────────────────────────────────────────────────
        recommendations = []
        if row['error_count'] > 5:
            recommendations.append("Investigate and fix build errors before promoting to next stage.")
        if row['test_pass_rate'] < 70:
            recommendations.append("Review failing tests — improve stability before deployment.")
        if row['code_coverage'] < 50:
            recommendations.append("Increase test coverage to ≥70% before proceeding to deploy.")
        if row['cpu_usage_pct'] > 80:
            recommendations.append("Scale up compute resources or optimise CPU-heavy build steps.")
        if row['memory_usage_pct'] > 85:
            recommendations.append("Investigate memory leaks or increase agent memory allocation.")
        if row['flaky_test_count'] > 3:
            recommendations.append("Fix flaky tests — a top predictor of pipeline instability.")
        if row['retry_count'] > 1:
            recommendations.append("Find root cause of retries to prevent cascading failures.")
        if row['network_latency_ms'] > 500:
            recommendations.append("Check network config; consider regional routing optimisation.")
        if row['timeout_occurred']:
            recommendations.append("Review timeout thresholds and split long-running pipeline jobs.")
        if not recommendations:
            recommendations.append("Pipeline health is excellent — safe to proceed with deployment.")

        result_payload = {
            'prediction':      prediction,
            'label':           'FAILURE' if prediction == 1 else 'SUCCESS',
            'probability':     round(probability * 100, 2),
            'risk_level':      risk_level,
            'risk_color':      risk_color,
            'risk_factors':    risk_factors,
            'recommendations': recommendations,
        }

        # ── Save to history ───────────────────────────────────────────────────
        try:
            _append_history({
                'id':        str(uuid.uuid4()),
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'inputs':    row,
                'result':    result_payload,
            })
        except Exception:
            pass   # never let history save break prediction response

        return jsonify(result_payload)

    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 400


@app.route('/api/download-pdf', methods=['POST'])
def download_pdf():
    """
    Receive prediction result + inputs as JSON,
    generate a styled PDF with ReportLab and return it as a download.
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
            HRFlowable, KeepTogether
        )
        from reportlab.graphics.shapes import Drawing, Rect, String
        from reportlab.graphics import renderPDF
    except ImportError:
        return jsonify({'error': 'reportlab not installed. Run: pip install reportlab'}), 503

    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON payload received.'}), 400

    result = data.get('result', {})
    inputs = data.get('inputs', {})

    # ── Colours ───────────────────────────────────────────────────────────────
    BLUE       = colors.HexColor('#1E88E5')
    GREEN      = colors.HexColor('#059669')
    GREEN_SOFT = colors.HexColor('#10B981')
    RED        = colors.HexColor('#DC2626')
    ORANGE     = colors.HexColor('#EA580C')
    AMBER      = colors.HexColor('#D97706')
    DARK       = colors.HexColor('#1A2744')
    MID        = colors.HexColor('#4A5568')
    LIGHT_BG   = colors.HexColor('#F0F9FF')
    WHITE      = colors.white
    BORDER     = colors.HexColor('#E8F0FE')

    risk_level = (result.get('risk_level') or 'HIGH').upper()
    label      = result.get('label', 'FAILURE')
    prob       = result.get('probability', 0)
    is_success = label == 'SUCCESS'

    # Same composite logic as the web result page:
    # SUCCESS always → green theme regardless of risk_level
    # FAILURE        → severity colour (amber for MEDIUM, red for HIGH)
    theme_key = f"{label}_{risk_level}"

    PDF_THEMES = {
        'SUCCESS_LOW':    dict(hero_bg='#DCFCE7', hero_border='#6EE7B7',
                               label_color=GREEN,  tag='PASSED  -  LOW RISK',     tag_bg='#D1FAE5'),
        'SUCCESS_MEDIUM': dict(hero_bg='#D1FAE5', hero_border='#86EFAC',
                               label_color=GREEN_SOFT, tag='PASSED  -  MEDIUM RISK', tag_bg='#D1FAE5'),
        'FAILURE_LOW':    dict(hero_bg='#FEF3C7', hero_border='#FCD34D',
                               label_color=AMBER,  tag='FAILED  -  LOW RISK',     tag_bg='#FEF3C7'),
        'FAILURE_MEDIUM': dict(hero_bg='#FFEDD5', hero_border='#FDBA74',
                               label_color=ORANGE, tag='FAILED  -  MEDIUM RISK',  tag_bg='#FFEDD5'),
        'FAILURE_HIGH':   dict(hero_bg='#FEE2E2', hero_border='#FCA5A5',
                               label_color=RED,    tag='FAILED  -  HIGH RISK',    tag_bg='#FEE2E2'),
    }
    PT = PDF_THEMES.get(theme_key) or (PDF_THEMES['SUCCESS_LOW'] if is_success else PDF_THEMES['FAILURE_HIGH'])

    LABEL_COLOR = PT['label_color']
    RISK_COLOR  = PT['label_color']   # used for metric cells
    HERO_BG     = colors.HexColor(PT['hero_bg'])
    HERO_BORDER = colors.HexColor(PT['hero_border'])
    VERDICT_TAG = PT['tag']
    TAG_BG      = colors.HexColor(PT['tag_bg'])

    # ── Document ──────────────────────────────────────────────────────────────
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm,  bottomMargin=2*cm,
    )
    W = A4[0] - 4*cm   # usable width

    # ── Styles ────────────────────────────────────────────────────────────────
    base = getSampleStyleSheet()

    def S(name, **kw):
        s = ParagraphStyle(name, **kw)
        return s

    sTitle  = S('sTitle',  fontName='Helvetica-Bold',   fontSize=22, textColor=DARK,       spaceAfter=4,  leading=26)
    sSub    = S('sSub',    fontName='Helvetica',         fontSize=10, textColor=MID,        spaceAfter=2)
    sSec    = S('sSec',    fontName='Helvetica-Bold',    fontSize=12, textColor=DARK,       spaceBefore=14, spaceAfter=6)
    sBody   = S('sBody',   fontName='Helvetica',         fontSize=9,  textColor=MID,        leading=14)
    sBold   = S('sBold',   fontName='Helvetica-Bold',    fontSize=9,  textColor=DARK,       leading=14)
    sLabel  = S('sLabel',  fontName='Helvetica-Bold',    fontSize=7,  textColor=colors.HexColor('#A0AEC0'),
                           spaceAfter=1, textTransform='uppercase', leading=9)
    sCenter = S('sCenter', fontName='Helvetica-Bold',    fontSize=9,  textColor=DARK,       alignment=TA_CENTER, leading=13)
    sSmall  = S('sSmall',  fontName='Helvetica',         fontSize=7.5,textColor=MID,        leading=11)
    sRec    = S('sRec',    fontName='Helvetica',         fontSize=8.5,textColor=MID,        leading=13, leftIndent=10)

    story = []

    # ── Header bar ────────────────────────────────────────────────────────────
    now_str = datetime.now().strftime('%Y-%m-%d  %H:%M:%S')
    header_data = [[
        Paragraph('<b>PipeGuard AI</b>',
                  S('hd', fontName='Helvetica-Bold', fontSize=15, textColor=BLUE)),
        Paragraph(f'CI/CD Pipeline Failure Prediction Report<br/>'
                  f'<font size="8" color="#718096">Generated: {now_str}</font>',
                  S('hd2', fontName='Helvetica', fontSize=9, textColor=MID, alignment=1)),
    ]]
    header_tbl = Table(header_data, colWidths=[W*0.45, W*0.55])
    header_tbl.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (-1,-1), LIGHT_BG),
        ('BOX',          (0,0), (-1,-1), 1, BORDER),
        ('TOPPADDING',   (0,0), (-1,-1), 10),
        ('BOTTOMPADDING',(0,0), (-1,-1), 10),
        ('LEFTPADDING',  (0,0), (-1,-1), 14),
        ('RIGHTPADDING', (0,0), (-1,-1), 14),
        ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(header_tbl)
    story.append(Spacer(1, 0.4*cm))

    # ── Verdict banner ────────────────────────────────────────────────────────
    verdict_data = [[
        # Left: tag pill + big label
        [
            Paragraph(VERDICT_TAG,
                      S('vtag', fontName='Helvetica-Bold', fontSize=8.5,
                        textColor=LABEL_COLOR, spaceAfter=6)),
            Paragraph(f'<b>{label}</b>',
                      S('vl', fontName='Helvetica-Bold', fontSize=22,
                        textColor=LABEL_COLOR, leading=24)),
        ],
        # Right: probability details
        Paragraph(
            f'Failure Probability: <b>{prob}%</b><br/>'
            f'Risk Level: <b>{risk_level}</b><br/>'
            f'Branch: <b>{inputs.get("branch_type","—")}</b>  |  '
            f'Stage: <b>{inputs.get("pipeline_stage","—")}</b>  |  '
            f'Cloud: <b>{inputs.get("cloud_provider","—")}</b>',
            S('vd', fontName='Helvetica', fontSize=9, textColor=MID, leading=14)),
    ]]
    verdict_tbl = Table(verdict_data, colWidths=[W*0.42, W*0.58])
    verdict_tbl.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (-1,-1), HERO_BG),
        ('BOX',          (0,0), (-1,-1), 1.5, HERO_BORDER),
        ('TOPPADDING',   (0,0), (-1,-1), 14),
        ('BOTTOMPADDING',(0,0), (-1,-1), 14),
        ('LEFTPADDING',  (0,0), (-1,-1), 16),
        ('RIGHTPADDING', (0,0), (-1,-1), 16),
        ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(verdict_tbl)
    story.append(Spacer(1, 0.5*cm))

    # ── Key metrics row ────────────────────────────────────────────────────────
    def metric_cell(sym, val, lbl, color=DARK):
        return [
            Paragraph(sym, S('mi', fontName='Helvetica-Bold', fontSize=11,
                              textColor=BLUE, alignment=TA_CENTER)),
            Paragraph(str(val), S('mv', fontName='Helvetica-Bold', fontSize=11,
                                   textColor=color, alignment=TA_CENTER)),
            Paragraph(lbl, S('ml', fontName='Helvetica', fontSize=7, textColor=MID,
                              alignment=TA_CENTER)),
        ]

    # Prediction gets label colour (green for SUCCESS, red for FAILURE)
    PRED_COLOR = LABEL_COLOR
    day_names = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
    met_rows = [
        metric_cell('[P]', label,                                       'Prediction',   PRED_COLOR),
        metric_cell('[%]', f'{prob}%',                                  'Failure Prob.', RISK_COLOR),
        metric_cell('[R]', risk_level,                                  'Risk Level',    RISK_COLOR),
        metric_cell('[T]', f'{inputs.get("build_duration_sec","—")}s',  'Build Duration'),
        metric_cell('[Q]', f'{inputs.get("test_pass_rate","—")}%',      'Test Pass Rate'),
        metric_cell('[C]', f'{inputs.get("cpu_usage_pct","—")}%',       'CPU Usage'),
    ]
    # Transpose: each metric_cell is a column of 3 rows
    rows = [[mc[0] for mc in met_rows],
            [mc[1] for mc in met_rows],
            [mc[2] for mc in met_rows]]
    col_w = W / 6
    met_tbl = Table(rows, colWidths=[col_w]*6, rowHeights=[0.5*cm, 0.6*cm, 0.35*cm])
    met_tbl.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (-1,-1), WHITE),
        ('BOX',          (0,0), (-1,-1), 1,   BORDER),
        ('INNERGRID',    (0,0), (-1,-1), 0.5, BORDER),
        ('TOPPADDING',   (0,0), (-1,-1), 4),
        ('BOTTOMPADDING',(0,0), (-1,-1), 4),
        ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
        ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(met_tbl)
    story.append(Spacer(1, 0.5*cm))

    # ── Risk factors + Recommendations side by side ───────────────────────────
    risk_factors    = result.get('risk_factors', [])
    recommendations = result.get('recommendations', [])

    # Plain ASCII markers — reliable in all ReportLab fonts
    RF_COLORS = {'HIGH': '#DC2626', 'MEDIUM': '#EA580C', 'LOW': '#059669'}

    def rf_cell(text, level):
        marker = '(!)' if level == 'HIGH' else '(-)' if level == 'MEDIUM' else '(+)'
        col    = RF_COLORS.get(level.upper(), '#718096')
        return Paragraph(f'<font color="{col}"><b>{marker}</b></font>  {text}',
                         S('rf', fontName='Helvetica', fontSize=8.5, textColor=MID,
                           leading=13, spaceBefore=3))

    def rec_cell(i, text):
        return Paragraph(f'<font color="#1E88E5"><b>{i}.</b></font>  {text}',
                         S('rc', fontName='Helvetica', fontSize=8.5, textColor=MID,
                           leading=13, spaceBefore=3))

    rf_content  = [Paragraph('<b>Risk Factors Detected</b>',
                              S('rft', fontName='Helvetica-Bold', fontSize=10, textColor=DARK, spaceAfter=6))]
    rf_content += [rf_cell(f, risk_level) for f in risk_factors]

    rec_content = [Paragraph('<b>Actionable Recommendations</b>',
                              S('rct', fontName='Helvetica-Bold', fontSize=10, textColor=DARK, spaceAfter=6))]
    rec_content += [rec_cell(i+1, r) for i, r in enumerate(recommendations)]

    from reportlab.platypus import Frame, FrameBreak
    detail_data = [[rf_content, rec_content]]
    detail_tbl = Table(detail_data, colWidths=[W*0.48, W*0.48],
                       spaceBefore=0, spaceAfter=0,
                       hAlign='LEFT')
    detail_tbl.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (0,0), colors.HexColor('#FFF8F8')),
        ('BACKGROUND',   (1,0), (1,0), colors.HexColor('#F0FFF4')),
        ('BOX',          (0,0), (0,0), 1, colors.HexColor('#FCA5A5')),
        ('BOX',          (1,0), (1,0), 1, colors.HexColor('#86EFAC')),
        ('TOPPADDING',   (0,0), (-1,-1), 12),
        ('BOTTOMPADDING',(0,0), (-1,-1), 12),
        ('LEFTPADDING',  (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
        ('VALIGN',       (0,0), (-1,-1), 'TOP'),
    ]))
    story.append(detail_tbl)
    story.append(Spacer(1, 0.5*cm))

    # ── Input summary table ───────────────────────────────────────────────────
    story.append(HRFlowable(width=W, thickness=1, color=BORDER))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph('<b>Pipeline Input Summary</b>',
                            S('st', fontName='Helvetica-Bold', fontSize=11, textColor=DARK, spaceAfter=8)))

    LABELS = {
        'branch_type':'Branch Type','pipeline_stage':'Stage','cloud_provider':'Cloud',
        'trigger_type':'Trigger','build_duration_sec':'Build Duration (s)',
        'commit_frequency':'Commit Freq.','test_pass_rate':'Test Pass (%)','code_coverage':'Coverage (%)',
        'error_count':'Errors','warning_count':'Warnings','build_queue_time_sec':'Queue Time (s)',
        'cpu_usage_pct':'CPU (%)','memory_usage_pct':'Memory (%)','network_latency_ms':'Latency (ms)',
        'num_changed_files':'Changed Files','num_contributors':'Contributors',
        'dependency_updates':'Dep Updates','retry_count':'Retries',
        'test_execution_time_sec':'Test Exec (s)','infra_cost_estimate':'Infra Cost ($)',
        'timeout_occurred':'Timeout','flaky_test_count':'Flaky Tests','artifact_size_mb':'Artifact (MB)',
        'day_of_week':'Day','hour_of_day':'Hour',
    }
    day_names_full = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
    def fmt(k, v):
        if k == 'timeout_occurred': return 'Yes' if v else 'No'
        if k == 'day_of_week':      return day_names_full[int(v)] if 0 <= int(v) <= 6 else str(v)
        if k == 'hour_of_day':      return f'{v}:00'
        return str(v)

    pairs = [(lbl, fmt(k, inputs[k])) for k, lbl in LABELS.items() if k in inputs]
    # 4 columns: key / val / key / val
    cols = 4
    rows_input = []
    for i in range(0, len(pairs), 2):
        row = []
        for j in range(2):
            if i+j < len(pairs):
                k_lbl, v_lbl = pairs[i+j]
                row += [Paragraph(k_lbl, S(f'ik{i}{j}', fontName='Helvetica-Bold', fontSize=7.5,
                                           textColor=MID)),
                        Paragraph(v_lbl, S(f'iv{i}{j}', fontName='Helvetica', fontSize=8.5,
                                           textColor=DARK))]
            else:
                row += [Paragraph('', sBody), Paragraph('', sBody)]
        rows_input.append(row)

    cw = W / cols
    inp_tbl = Table(rows_input, colWidths=[cw*0.55, cw*0.45]*2)
    inp_tbl.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (-1,-1), WHITE),
        ('ROWBACKGROUNDS',(0,0),(-1,-1), [WHITE, colors.HexColor('#F8FAFF')]),
        ('BOX',          (0,0), (-1,-1), 1,   BORDER),
        ('INNERGRID',    (0,0), (-1,-1), 0.4, BORDER),
        ('TOPPADDING',   (0,0), (-1,-1), 4),
        ('BOTTOMPADDING',(0,0), (-1,-1), 4),
        ('LEFTPADDING',  (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(inp_tbl)
    story.append(Spacer(1, 0.4*cm))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(HRFlowable(width=W, thickness=0.5, color=BORDER))
    story.append(Spacer(1, 0.15*cm))
    story.append(Paragraph(
        f'PipeGuard AI  |  CI/CD Pipeline Failure Prediction System  |  CatBoost ML  |  {now_str}',
        S('ft', fontName='Helvetica', fontSize=7, textColor=colors.HexColor('#A0AEC0'), alignment=TA_CENTER)
    ))

    # ── Build ─────────────────────────────────────────────────────────────────
    doc.build(story)
    buf.seek(0)

    filename = f"pipeguard_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    return send_file(
        buf,
        mimetype='application/pdf',
        as_attachment=True,
        download_name=filename,
    )


@app.route('/api/stats')
def api_stats():
    try:
        df = pd.read_csv('dataset/cicd_pipeline_data.csv')
        return jsonify({
            'total_runs':     len(df),
            'failure_rate':   round(df['failure'].mean() * 100, 1),
            'success_rate':   round((1 - df['failure'].mean()) * 100, 1),
            'avg_build_time': int(df['build_duration_sec'].mean()),
            'avg_test_pass':  round(df['test_pass_rate'].mean(), 1),
            'stage_failure':  df.groupby('pipeline_stage')['failure'].mean().mul(100).round(1).to_dict(),
            'cloud_failure':  df.groupby('cloud_provider')['failure'].mean().mul(100).round(1).to_dict(),
            'branch_failure': df.groupby('branch_type')['failure'].mean().mul(100).round(1).to_dict(),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 404


@app.route('/api/history', methods=['GET'])
def api_history():
    """Return all stored prediction records (newest first)."""
    records = _load_history()
    return jsonify(records)

@app.route('/api/history/<record_id>', methods=['DELETE'])
def api_history_delete(record_id):
    """Delete a single history record by id."""
    records = _load_history()
    before  = len(records)
    records = [r for r in records if r.get('id') != record_id]
    _save_history(records)
    return jsonify({'deleted': before - len(records)})

@app.route('/api/history/clear', methods=['POST'])
def api_history_clear():
    """Delete all history records."""
    _save_history([])
    return jsonify({'cleared': True})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV', 'development') != 'production'
    app.run(debug=debug, host='0.0.0.0', port=port)














































































