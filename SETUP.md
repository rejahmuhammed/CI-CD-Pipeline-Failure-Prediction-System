# 🛠️ PipeGuard AI — Setup Guide

Complete step-by-step instructions to run **PipeGuard AI** locally or deploy it to **Render.com**.

---

## 📋 Prerequisites

Before you start, make sure you have the following installed:

| Tool | Version | Download |
|------|---------|----------|
| **Python** | 3.9 or higher | [python.org](https://www.python.org/downloads/) |
| **Git** | Any recent version | [git-scm.com](https://git-scm.com/) |
| **pip** | Comes with Python | — |

To verify your setup, open a terminal and run:

```bash
python --version    # should show Python 3.9+
git --version       # should show git version
pip --version       # should show pip version
```

---

## 🖥️ Local Setup (Run on Your Computer)

### Step 1 — Clone the Repository

```bash
git clone https://github.com/rejahmuhammed/CI-CD-Pipeline-Failure-Prediction-System.git
cd CI-CD-Pipeline-Failure-Prediction-System
```

---

### Step 2 — Create a Virtual Environment *(Recommended)*

A virtual environment keeps the project's packages separate from your system Python.

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

> You should see `(venv)` appear at the start of your terminal prompt.

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `flask` — Web framework
- `catboost` — ML model *(largest package, may take a few minutes)*
- `pandas`, `numpy`, `scikit-learn` — Data processing
- `matplotlib`, `seaborn` — Graph generation
- `reportlab` — PDF export
- `gunicorn` — Production web server

> ⏱ First-time install takes **2–5 minutes** depending on your internet speed.

---

### Step 4 — Generate the Dataset

```bash
python generate_dataset.py
```

**What this does:**
- Creates the folder `dataset/` if it doesn't exist
- Generates `dataset/cicd_pipeline_data.csv` with **5,000 synthetic pipeline runs**
- Each row has 25 features + a `failure` label (0 or 1)

✅ Expected output:
```
Dataset saved → dataset/cicd_pipeline_data.csv
Rows: 5000 | Columns: 26
```

---

### Step 5 — Train the CatBoost Model

```bash
python train_model.py
```

**What this does:**
- Loads the dataset from `dataset/cicd_pipeline_data.csv`
- Trains a `CatBoostClassifier` with early stopping
- Saves the trained model → `models/catboost_model.cbm`
- Saves evaluation metrics → `models/metrics.csv`
- Generates **8 PNG graphs** → `graphs/` and `static/graphs/`

> ⏱ Training takes **30–90 seconds** on a standard laptop.

✅ Expected output:
```
Training CatBoost model...
Best iteration: 450
Accuracy:  0.938
F1-Score:  0.918
ROC-AUC:   0.933
Model saved → models/catboost_model.cbm
Graphs saved → graphs/
```

---

### Step 6 — Start the Flask App

```bash
python app.py
```

✅ Expected output:
```
[INFO] ✅ CatBoost model loaded from models/catboost_model.cbm
 * Running on http://0.0.0.0:5000
```

Now open your browser and go to:

> **http://localhost:5000**

---

## 📂 Folder Structure After Setup

```
CI-CD-Pipeline-Failure-Prediction-System/
├── dataset/
│   └── cicd_pipeline_data.csv    ← Generated in Step 4
├── models/
│   ├── catboost_model.cbm        ← Generated in Step 5
│   └── metrics.csv               ← Generated in Step 5
├── graphs/
│   ├── 01_eda_overview.png       ← Generated in Step 5
│   ├── 02_correlation_heatmap.png
│   └── ... (8 graphs total)
└── static/graphs/                ← Same graphs, served by Flask
```

---

## 🌐 Render.com Deployment

Deploy the app to the cloud for free with [Render.com](https://render.com).

### Step 1 — Push Code to GitHub

Make sure all files are committed and pushed:

```bash
git add .
git commit -m "ready for deployment"
git push origin main
```

---

### Step 2 — Create a Render Account

Go to [https://render.com](https://render.com) and sign up (free).  
You can sign up with your **GitHub account** for easier access.

---

### Step 3 — Create a New Web Service

1. Click **New +** in the top-right corner
2. Select **Web Service**
3. Choose **Connect a repository**
4. Select your GitHub repo: `CI-CD-Pipeline-Failure-Prediction-System`
5. Click **Connect**

---

### Step 4 — Configure the Service

Fill in the settings as follows:

| Field | Value |
|-------|-------|
| **Name** | `pipeguard-ai` *(or any name you like)* |
| **Region** | Choose closest to you |
| **Branch** | `main` |
| **Runtime** | `Python 3` |
| **Build Command** | `pip install -r requirements.txt && python generate_dataset.py && python train_model.py` |
| **Start Command** | `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120` |
| **Plan** | **Free** |

> 💡 If you have the `render.yaml` file in your repo, Render will **auto-fill** all these settings.

---

### Step 5 — Deploy

Click **Create Web Service**.

Render will:
1. Pull your code from GitHub
2. Run the build command (install packages + train model)
3. Start the gunicorn server

> ⏱ First deploy takes **8–15 minutes** because it installs CatBoost and trains the model.

---

### Step 6 — Access Your Live App

Once the deploy is complete, Render gives you a URL like:

> **https://pipeguard-ai.onrender.com**

Your app is now live on the internet! 🎉

---

## ⚠️ Important Notes for Render Free Tier

| Limitation | Details |
|-----------|---------|
| **Sleep after inactivity** | App sleeps after 15 min of no traffic. First request after sleep takes ~30 seconds to wake up. |
| **Ephemeral disk** | Files generated during build (model, graphs) exist for the lifetime of the deploy but reset on each new deploy. |
| **RAM limit** | 512 MB — CatBoost fits within this. |
| **1 worker** | Only 1 gunicorn worker on free tier — concurrent requests are queued. |

---

## 🔄 Redeploying After Code Changes

Any time you push changes to GitHub, Render will **automatically redeploy**:

```bash
# Make your changes, then:
git add .
git commit -m "your message"
git push origin main
# → Render picks this up and rebuilds automatically
```

---

## 🐛 Troubleshooting

### `ModuleNotFoundError: No module named 'catboost'`
```bash
pip install catboost
```

### `Model not found. Run: python train_model.py`
You skipped Step 5. Run:
```bash
python train_model.py
```

### Port already in use
```bash
# Windows — find and kill the process using port 5000
netstat -ano | findstr :5000
taskkill /PID <pid_number> /F
```

### App crashes on Render with "Memory limit exceeded"
- CatBoost is memory-heavy during training
- Try upgrading to Render's **Starter** plan ($7/month) for 512MB → 1GB RAM

### Render build fails at `python train_model.py`
- Check the Render logs for the exact error
- Most common cause: dataset not generated first
- Verify build command starts with `python generate_dataset.py &&`

---

## 📞 Quick Reference

```bash
# Full local setup from scratch
git clone <repo-url>
cd CI-CD-Pipeline-Failure-Prediction-System
python -m venv venv && venv\Scripts\activate   # Windows
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
python app.py
# → Open http://localhost:5000
```
