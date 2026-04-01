# ⚡ PipeGuard AI — CI/CD Pipeline Failure Prediction System

A cloud-based DevOps monitoring system powered exclusively by **CatBoost ML**
to predict CI/CD pipeline failures before they reach production.

---

## 📁 Project Structure

```
cicd_prediction/
├── app.py                       ← Flask web application (CatBoost only)
├── generate_dataset.py          ← Synthetic dataset generator (5000 records)
├── train_model.py               ← CatBoost training + 8 evaluation graphs
├── requirements.txt
├── dataset/
│   └── cicd_pipeline_data.csv   ← 5000 pipeline run records, 25 features
├── models/
│   ├── catboost_model.cbm       ← Trained CatBoost model (generated after training)
│   └── metrics.csv              ← Accuracy / F1 / AUC metrics
├── graphs/                      ← 8 training & evaluation graphs (PNG)
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── graphs/                  ← Same graphs served by Flask dashboard
└── templates/
    ├── index.html               ← Animated landing page
    ├── predict.html             ← 25-feature prediction form
    └── dashboard.html           ← Analytics dashboard
```

---

## 🚀 Setup & Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Generate Dataset
```bash
python generate_dataset.py
```
Creates `dataset/cicd_pipeline_data.csv` with **5,000** realistic pipeline runs.

### Step 3 — Train CatBoost Model
```bash
python train_model.py
```
- Trains `CatBoostClassifier` with early stopping on validation set
- Saves trained model → `models/catboost_model.cbm`
- Saves metrics      → `models/metrics.csv`
- Generates 8 graphs → `graphs/`  and  `static/graphs/`

### Step 4 — Launch Flask App
```bash
python app.py
```
Open **http://localhost:5000**

---

## 📊 CatBoost Model Performance

| Metric    | Score  |
|-----------|--------|
| Accuracy  | ~93.8% |
| Precision | ~94.6% |
| Recall    | ~89.3% |
| F1-Score  | ~91.8% |
| ROC-AUC   | ~93.3% |

*(Exact values after training are saved to `models/metrics.csv`)*

---

## 🧠 Dataset Features (25 total)

**Categorical (4) — handled natively by CatBoost**
- `branch_type` — main / feature / hotfix / release / develop
- `pipeline_stage` — build / test / integration / deploy
- `cloud_provider` — AWS / GCP / Azure / On-Prem
- `trigger_type` — push / pull_request / scheduled / manual

**Numerical (21)**
- Build:     `build_duration_sec`, `build_queue_time_sec`, `artifact_size_mb`
- Tests:     `test_pass_rate`, `code_coverage`, `test_execution_time_sec`, `flaky_test_count`
- Errors:    `error_count`, `warning_count`, `retry_count`, `timeout_occurred`
- Resources: `cpu_usage_pct`, `memory_usage_pct`, `network_latency_ms`, `infra_cost_estimate`
- Code:      `commit_frequency`, `num_changed_files`, `num_contributors`, `dependency_updates`
- Time:      `day_of_week`, `hour_of_day`

---

## 🌐 Pages

| Page       | URL          | Description                                         |
|------------|--------------|-----------------------------------------------------|
| Landing    | `/`          | Animated landing with pipeline flow & metrics       |
| Predict    | `/predict`   | Submit 25 pipeline features → get instant AI result |
| Dashboard  | `/dashboard` | All 8 training graphs + live dataset statistics     |

## 🔌 REST API

| Endpoint       | Method | Description                                    |
|----------------|--------|------------------------------------------------|
| `/api/predict` | POST   | JSON pipeline data → prediction + risk analysis |
| `/api/stats`   | GET    | Dataset stats: failure rates by stage/cloud     |

---

## ⚙️ Why CatBoost?
- Natively handles categorical features — no one-hot encoding needed
- Efficient on structured DevOps tabular data
- Built-in early stopping prevents overfitting
- High accuracy with minimal hyperparameter tuning
- Fast real-time inference for live pipeline monitoring

















