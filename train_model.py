"""
CI/CD Pipeline Failure Prediction System
Model Training Script — CatBoost Classifier
=============================================
Steps:
  1. Load / generate dataset
  2. Split  →  Train 68% | Val 12% | Test 20%
  3. Build CatBoost Pool  (categoricals as object dtype, by name)
  4. Train CatBoostClassifier with early stopping
  5. Evaluate on held-out test set
  6. Save model   → models/catboost_model.cbm
  7. Save metrics → models/metrics.csv
  8. Generate 8 evaluation graphs → graphs/ & static/graphs/
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os, shutil, warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    precision_recall_curve, average_precision_score,
    classification_report
)

# ── Aesthetics ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#F8FAFB',
    'axes.facecolor':   '#FFFFFF',
    'axes.edgecolor':   '#D1D9E0',
    'axes.labelcolor':  '#2D3748',
    'xtick.color':      '#4A5568',
    'ytick.color':      '#4A5568',
    'text.color':       '#2D3748',
    'grid.color':       '#EDF2F7',
    'grid.alpha':       0.8,
    'font.family':      'DejaVu Sans',
    'font.size':        11,
})
BLUE   = '#1E88E5'
GREEN  = '#00C853'
RED    = '#E53E3E'
ORANGE = '#F6AD55'
TEAL   = '#00BCD4'
PURPLE = '#7C3AED'
DARK   = '#2D3748'

os.makedirs('graphs',        exist_ok=True)
os.makedirs('models',        exist_ok=True)
os.makedirs('static/graphs', exist_ok=True)

print("=" * 65)
print("   CI/CD Pipeline Failure Prediction — CatBoost Training")
print("=" * 65)

# ── 1. Load / generate dataset ─────────────────────────────────────────────────
dataset_path = 'dataset/cicd_pipeline_data.csv'
if not os.path.exists(dataset_path):
    print("\n[INFO] Dataset not found — generating now...")
    from generate_dataset import generate_dataset
    df = generate_dataset()
else:
    df = pd.read_csv(dataset_path)
    print(f"\n[INFO] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} cols")

df_model = df.drop(columns=['timestamp'])

CAT_FEATURES = ['branch_type', 'pipeline_stage', 'cloud_provider', 'trigger_type']
NUM_FEATURES  = [c for c in df_model.columns if c not in CAT_FEATURES + ['failure']]

# ── Critical fix: force categorical columns to plain object dtype ──────────────
# pandas StringDtype (storage='python') is not compatible with CatBoost Pool.
for c in CAT_FEATURES:
    df_model[c] = df_model[c].astype(object)

X = df_model.drop(columns=['failure'])
y = df_model['failure']

# ── 2. Split ───────────────────────────────────────────────────────────────────
print("\n[STEP 1] Splitting data  (Train 68% | Val 12% | Test 20%)")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
X_train, X_val,  y_train, y_val  = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train)
print(f"  Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")

# ── 3. CatBoost Pools  (cat_features passed by column NAME — safest approach) ─
train_pool = Pool(X_train, y_train, cat_features=CAT_FEATURES)
val_pool   = Pool(X_val,   y_val,   cat_features=CAT_FEATURES)
test_pool  = Pool(X_test,  y_test,  cat_features=CAT_FEATURES)

# ── EDA Graph 1: Overview ──────────────────────────────────────────────────────
print("\n[STEP 2] Generating EDA graphs...")
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('CI/CD Pipeline Dataset — Exploratory Data Analysis',
             fontsize=16, fontweight='bold', color=DARK, y=0.98)

counts = y.value_counts().sort_index()
bars = axes[0,0].bar(['SUCCESS','FAILURE'], [counts.get(0,0), counts.get(1,0)],
                     color=[GREEN, RED], edgecolor='white', linewidth=1.5, width=0.5)
axes[0,0].set_title('Class Distribution', fontweight='bold', fontsize=13)
axes[0,0].set_ylabel('Count')
for b, v in zip(bars, [counts.get(0,0), counts.get(1,0)]):
    axes[0,0].text(b.get_x()+b.get_width()/2, b.get_height()+30,
                   f'{v}\n({v/len(y)*100:.1f}%)', ha='center', fontweight='bold', fontsize=10)

stage_fail = df.groupby('pipeline_stage')['failure'].mean() * 100
col_s = [BLUE if v < 30 else ORANGE if v < 50 else RED for v in stage_fail.values]
axes[0,1].bar(stage_fail.index, stage_fail.values, color=col_s, edgecolor='white', width=0.5)
axes[0,1].set_title('Failure Rate by Pipeline Stage (%)', fontweight='bold', fontsize=13)
axes[0,1].set_ylabel('Failure Rate (%)')
for i, v in enumerate(stage_fail.values):
    axes[0,1].text(i, v+0.5, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=10)

axes[0,2].hist(df[df.failure==0]['error_count'], bins=25, alpha=0.7,
               color=GREEN, label='Success', edgecolor='white')
axes[0,2].hist(df[df.failure==1]['error_count'], bins=25, alpha=0.7,
               color=RED,   label='Failure', edgecolor='white')
axes[0,2].set_title('Error Count Distribution', fontweight='bold', fontsize=13)
axes[0,2].set_xlabel('Error Count'); axes[0,2].set_ylabel('Frequency')
axes[0,2].legend(); axes[0,2].set_xlim(0, 40)

axes[1,0].hist(df[df.failure==0]['test_pass_rate'], bins=30, alpha=0.7,
               color=GREEN, label='Success', edgecolor='white')
axes[1,0].hist(df[df.failure==1]['test_pass_rate'], bins=30, alpha=0.7,
               color=RED,   label='Failure', edgecolor='white')
axes[1,0].set_title('Test Pass Rate Distribution', fontweight='bold', fontsize=13)
axes[1,0].set_xlabel('Test Pass Rate (%)'); axes[1,0].set_ylabel('Frequency')
axes[1,0].legend()

branch_fail = df.groupby('branch_type')['failure'].mean() * 100
clrs = [BLUE, GREEN, ORANGE, RED, TEAL][:len(branch_fail)]
axes[1,1].barh(branch_fail.index, branch_fail.values, color=clrs, edgecolor='white')
axes[1,1].set_title('Failure Rate by Branch Type (%)', fontweight='bold', fontsize=13)
axes[1,1].set_xlabel('Failure Rate (%)')
for i, v in enumerate(branch_fail.values):
    axes[1,1].text(v+0.3, i, f'{v:.1f}%', va='center', fontweight='bold', fontsize=10)

hour_fail = df.groupby('hour_of_day')['failure'].mean() * 100
axes[1,2].bar(hour_fail.index, hour_fail.values,
              color=[RED if v > hour_fail.mean() else BLUE for v in hour_fail.values],
              edgecolor='white')
axes[1,2].axhline(hour_fail.mean(), color=ORANGE, linestyle='--', lw=2, label='Average')
axes[1,2].set_title('Failure Rate by Hour of Day', fontweight='bold', fontsize=13)
axes[1,2].set_xlabel('Hour (0–23)'); axes[1,2].set_ylabel('Failure Rate (%)')
axes[1,2].legend()

plt.tight_layout()
plt.savefig('graphs/01_eda_overview.png', dpi=130, bbox_inches='tight'); plt.close()
print("  ✓ 01_eda_overview.png")

# EDA Graph 2: Correlation Heatmap
fig, ax = plt.subplots(figsize=(16, 13))
num_cols = NUM_FEATURES + ['failure']
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
            cmap=sns.diverging_palette(220, 10, as_cmap=True),
            center=0, ax=ax, annot_kws={'size': 8},
            linewidths=0.5, linecolor='#EDF2F7', cbar_kws={'shrink': 0.8})
ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', color=DARK, pad=15)
plt.tight_layout()
plt.savefig('graphs/02_correlation_heatmap.png', dpi=120, bbox_inches='tight'); plt.close()
print("  ✓ 02_correlation_heatmap.png")

# EDA Graph 3: Key Feature Distributions
key_feats = ['build_duration_sec', 'test_pass_rate', 'code_coverage',
             'cpu_usage_pct', 'memory_usage_pct', 'network_latency_ms']
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Key Feature Distributions by Pipeline Outcome',
             fontsize=15, fontweight='bold', color=DARK, y=0.98)
for ax, feat in zip(axes.flat, key_feats):
    ax.hist(df[df.failure==0][feat], bins=35, alpha=0.65, color=GREEN,
            label='Success', edgecolor='white', density=True)
    ax.hist(df[df.failure==1][feat], bins=35, alpha=0.65, color=RED,
            label='Failure', edgecolor='white', density=True)
    ax.set_title(feat.replace('_', ' ').title(), fontweight='bold')
    ax.set_ylabel('Density'); ax.legend(fontsize=9); ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig('graphs/03_feature_distributions.png', dpi=130, bbox_inches='tight'); plt.close()
print("  ✓ 03_feature_distributions.png")

# ── 4. Train CatBoost ──────────────────────────────────────────────────────────
print("\n[STEP 3] Training CatBoost Classifier...")

model = CatBoostClassifier(
    iterations             = 1000,
    learning_rate          = 0.03,
    depth                  = 8,
    l2_leaf_reg            = 5,
    min_data_in_leaf       = 20,
    bagging_temperature    = 0.5,
    random_strength        = 0.5,
    border_count           = 254,
    eval_metric            = 'AUC',
    loss_function          = 'Logloss',
    random_seed            = 42,
    verbose                = 100,
    early_stopping_rounds  = 80,
    task_type              = 'CPU',
    auto_class_weights     = 'Balanced',
)

model.fit(
    train_pool,
    eval_set       = val_pool,
    use_best_model = True,
    plot           = False,
)

model.save_model('models/catboost_model.cbm')
print("\n[INFO] ✅ CatBoost model saved → models/catboost_model.cbm")

# ── 5. Evaluate ────────────────────────────────────────────────────────────────
print("\n[STEP 4] Evaluating on test set...")
y_pred = model.predict(test_pool)
y_prob = model.predict_proba(test_pool)[:, 1]

acc  = accuracy_score(y_test,  y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test,    y_pred)
f1   = f1_score(y_test,        y_pred)
auc  = roc_auc_score(y_test,   y_prob)

print(f"\n  Accuracy  : {acc:.4f}")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1-Score  : {f1:.4f}")
print(f"  ROC-AUC   : {auc:.4f}")
print("\n" + classification_report(y_test, y_pred, target_names=['SUCCESS', 'FAILURE']))

pd.DataFrame([{
    'accuracy':  round(acc,  4),
    'precision': round(prec, 4),
    'recall':    round(rec,  4),
    'f1_score':  round(f1,   4),
    'roc_auc':   round(auc,  4),
}]).to_csv('models/metrics.csv', index=False)
print("  ✅ Metrics saved → models/metrics.csv")

# ── Graph 4: ROC + PR Curves ───────────────────────────────────────────────────
print("\n[STEP 5] Generating evaluation graphs...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('CatBoost Model — ROC & Precision-Recall Curves',
             fontsize=15, fontweight='bold', color=DARK)

fpr, tpr, _ = roc_curve(y_test, y_prob)
ax1.plot(fpr, tpr, color=BLUE, lw=2.5, label=f'CatBoost  AUC = {auc:.4f}')
ax1.fill_between(fpr, tpr, alpha=0.10, color=BLUE)
ax1.plot([0,1],[0,1], '--', color='gray', lw=1.5, label='Random Classifier')
ax1.set_xlabel('False Positive Rate', fontsize=12)
ax1.set_ylabel('True Positive Rate', fontsize=12)
ax1.set_title('ROC Curve', fontweight='bold', fontsize=14)
ax1.legend(fontsize=11); ax1.grid(True, alpha=0.4)
ax1.set_xlim([-0.01, 1.01]); ax1.set_ylim([-0.01, 1.02])

pc, rc, _ = precision_recall_curve(y_test, y_prob)
ap = average_precision_score(y_test, y_prob)
ax2.plot(rc, pc, color=GREEN, lw=2.5, label=f'CatBoost  AP = {ap:.4f}')
ax2.fill_between(rc, pc, alpha=0.10, color=GREEN)
ax2.axhline(y_test.mean(), color='gray', linestyle='--',
            label=f'Baseline ({y_test.mean():.3f})')
ax2.set_xlabel('Recall', fontsize=12); ax2.set_ylabel('Precision', fontsize=12)
ax2.set_title('Precision-Recall Curve', fontweight='bold', fontsize=14)
ax2.legend(fontsize=11); ax2.grid(True, alpha=0.4)
ax2.set_xlim([-0.01, 1.01]); ax2.set_ylim([-0.01, 1.02])

plt.tight_layout()
plt.savefig('graphs/04_roc_pr_curves.png', dpi=130, bbox_inches='tight'); plt.close()
print("  ✓ 04_roc_pr_curves.png")

# ── Graph 5: Confusion Matrix ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Confusion Matrix & Metrics Summary', fontsize=15, fontweight='bold', color=DARK)

cm  = confusion_matrix(y_test, y_pred)
lbl = [['TN','FP'],['FN','TP']]
ann = np.array([[f'{lbl[i][j]}\n{cm[i,j]}' for j in range(2)] for i in range(2)])
sns.heatmap(cm, annot=ann, fmt='', cmap='Blues', ax=axes[0],
            xticklabels=['Predicted\nSUCCESS','Predicted\nFAILURE'],
            yticklabels=['Actual\nSUCCESS','Actual\nFAILURE'],
            linewidths=2, linecolor='white', cbar=False,
            annot_kws={'size': 16, 'fontweight': 'bold'})
axes[0].set_title('Confusion Matrix', fontweight='bold', fontsize=14)

met   = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1-Score': f1, 'ROC-AUC': auc}
bars  = axes[1].bar(list(met.keys()), list(met.values()),
                    color=[BLUE, GREEN, ORANGE, TEAL, PURPLE],
                    edgecolor='white', linewidth=1.5, width=0.55)
axes[1].set_ylim(0, 1.12); axes[1].set_ylabel('Score')
axes[1].set_title('Performance Metrics', fontweight='bold', fontsize=14)
axes[1].axhline(0.9, color='gray', linestyle='--', alpha=0.5)
for b, v in zip(bars, met.values()):
    axes[1].text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                 f'{v:.4f}', ha='center', fontweight='bold', fontsize=11)
axes[1].grid(True, alpha=0.4, axis='y')

plt.tight_layout()
plt.savefig('graphs/05_confusion_metrics.png', dpi=130, bbox_inches='tight'); plt.close()
print("  ✓ 05_confusion_metrics.png")

# ── Graph 6: Feature Importance ────────────────────────────────────────────────
feat_imp = pd.Series(model.get_feature_importance(),
                     index=X.columns).sort_values(ascending=True)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9))
fig.suptitle('CatBoost Feature Importance Analysis', fontsize=15, fontweight='bold', color=DARK)

col_fi = [RED    if v > feat_imp.quantile(0.75) else
          ORANGE if v > feat_imp.quantile(0.50) else BLUE
          for v in feat_imp.values]
feat_imp.plot(kind='barh', ax=ax1, color=col_fi, edgecolor='white')
ax1.set_title('All Features — Importance Score', fontweight='bold', fontsize=13)
ax1.set_xlabel('Importance Score'); ax1.grid(True, alpha=0.4, axis='x')

top10 = feat_imp.tail(10)
top10.plot(kind='barh', ax=ax2,
           color=[GREEN if i >= 7 else BLUE for i in range(10)], edgecolor='white')
ax2.set_title('Top 10 Most Important Features', fontweight='bold', fontsize=13)
ax2.set_xlabel('Importance Score')
for i, (val, _) in enumerate(zip(top10.values, top10.index)):
    ax2.text(val + 0.1, i, f'{val:.2f}', va='center', fontsize=9)
ax2.grid(True, alpha=0.4, axis='x')

plt.tight_layout()
plt.savefig('graphs/06_feature_importance.png', dpi=130, bbox_inches='tight'); plt.close()
print("  ✓ 06_feature_importance.png")

# ── Graph 7: Learning Curves ───────────────────────────────────────────────────
try:
    er = model.get_evals_result()

    # CatBoost stores results under 'learn' and 'validation' (or 'eval')
    learn_key = 'learn'
    val_key   = 'validation' if 'validation' in er else 'eval'

    # Loss is always available under the loss_function name
    tr_loss = er[learn_key]['Logloss']
    vl_loss = er[val_key]['Logloss']

    # AUC key: try both 'AUC' and 'AUC:BinClass'
    auc_key = None
    for k in ('AUC', 'AUC:BinClass', 'AUC:CrossEntropy'):
        if k in er.get(val_key, {}):
            auc_key = k
            break

    iters = range(1, len(tr_loss) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Training & Validation Learning Curves',
                 fontsize=15, fontweight='bold', color=DARK)

    a1.plot(iters, tr_loss, color=BLUE, lw=2,   label='Train Loss')
    a1.plot(iters, vl_loss, color=RED,  lw=2,   label='Validation Loss', linestyle='--')
    a1.fill_between(iters, tr_loss, vl_loss, alpha=0.08, color=ORANGE)
    a1.set_xlabel('Iterations'); a1.set_ylabel('Log Loss')
    a1.set_title('Log Loss Curve', fontweight='bold', fontsize=14)
    a1.legend(); a1.grid(True, alpha=0.4)

    if auc_key:
        vl_auc = er[val_key][auc_key]
        # learn AUC only available if eval_metric is set; fall back to val curve
        tr_auc = er[learn_key].get(auc_key, vl_auc)
        a2.plot(range(1, len(tr_auc)+1), tr_auc, color=GREEN, lw=2, label='Train AUC')
        a2.plot(range(1, len(vl_auc)+1), vl_auc, color=BLUE,  lw=2, label='Val AUC', linestyle='--')
        a2.set_title('AUC Learning Curve', fontweight='bold', fontsize=14)
        a2.set_ylabel('AUC Score')
    else:
        # Fallback: plot validation loss only, clearly labelled
        a2.plot(iters, vl_loss, color=GREEN, lw=2, label='Validation Loss')
        a2.set_title('Validation Loss Curve', fontweight='bold', fontsize=14)
        a2.set_ylabel('Log Loss')

    a2.set_xlabel('Iterations'); a2.legend(); a2.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig('graphs/07_learning_curves.png', dpi=130, bbox_inches='tight'); plt.close()
    print("  ✓ 07_learning_curves.png")
except Exception as e:
    print(f"  [WARN] Learning curve: {e}")

# ── Graph 8: Probability Distribution ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Prediction Probability Analysis', fontsize=15, fontweight='bold', color=DARK)

axes[0].hist(y_prob[y_test==0], bins=40, alpha=0.7, color=GREEN,
             label='True SUCCESS', edgecolor='white', density=True)
axes[0].hist(y_prob[y_test==1], bins=40, alpha=0.7, color=RED,
             label='True FAILURE', edgecolor='white', density=True)
axes[0].axvline(0.5, color=DARK, linestyle='--', lw=2, label='Decision Boundary (0.5)')
axes[0].set_xlabel('Predicted Failure Probability')
axes[0].set_ylabel('Density')
axes[0].set_title('Probability Score Distribution', fontweight='bold', fontsize=14)
axes[0].legend(); axes[0].grid(True, alpha=0.4)

thresholds  = np.arange(0.10, 0.91, 0.05)
f1_scores   = [f1_score(y_test, (y_prob>t).astype(int), zero_division=0) for t in thresholds]
prec_scores = [precision_score(y_test, (y_prob>t).astype(int), zero_division=0) for t in thresholds]
rec_scores  = [recall_score(y_test, (y_prob>t).astype(int), zero_division=0) for t in thresholds]

axes[1].plot(thresholds, f1_scores,   color=BLUE,  lw=2.5, label='F1 Score',  marker='o', ms=4)
axes[1].plot(thresholds, prec_scores, color=GREEN, lw=2.5, label='Precision', marker='s', ms=4)
axes[1].plot(thresholds, rec_scores,  color=RED,   lw=2.5, label='Recall',    marker='^', ms=4)
best_t = thresholds[np.argmax(f1_scores)]
axes[1].axvline(best_t, color=ORANGE, linestyle='--', lw=2, label=f'Best Threshold ({best_t:.2f})')
axes[1].set_xlabel('Decision Threshold'); axes[1].set_ylabel('Score')
axes[1].set_title('Metrics vs Decision Threshold', fontweight='bold', fontsize=14)
axes[1].legend(); axes[1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig('graphs/08_probability_analysis.png', dpi=130, bbox_inches='tight'); plt.close()
print("  ✓ 08_probability_analysis.png")

# ── Copy to static/ ────────────────────────────────────────────────────────────
for f in os.listdir('graphs'):
    if f.endswith('.png'):
        shutil.copy(f'graphs/{f}', f'static/graphs/{f}')
print("\n  ✅ All graphs copied → static/graphs/")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("   ✅  CatBoost Training Complete!")
print(f"   Model   : models/catboost_model.cbm")
print(f"   Metrics : models/metrics.csv")
print(f"   Graphs  : graphs/  &  static/graphs/  (8 files)")
print(f"\n   Accuracy  = {acc:.4f}")
print(f"   Precision = {prec:.4f}")
print(f"   Recall    = {rec:.4f}")
print(f"   F1-Score  = {f1:.4f}")
print(f"   ROC-AUC   = {auc:.4f}")
print("=" * 65 + "\n")




















































