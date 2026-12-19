"""
05_evaluate.py -- Unified evaluation, comparison plots, ROC and PR curves.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib, os, sys, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_NPZ, MODELS_DIR, RESULTS_DIR, ensure_file_readable

from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score,
                              matthews_corrcoef, confusion_matrix,
                              roc_curve, precision_recall_curve)
import tensorflow as tf
from tensorflow import keras

print("=" * 60)
print("  Unified Evaluation")
print("=" * 60)

ensure_file_readable(DATA_NPZ, "preprocessed splits.npz")
data = np.load(DATA_NPZ, allow_pickle=True)
X_test, y_test = data["X_test"], data["y_test"]
print(f"Test set: {X_test.shape}")

COLORS = {
    "XGBoost"      : "#E91E63",
    "Random Forest": "#2196F3",
    "LightGBM"     : "#4CAF50",
    "1D CNN"       : "#FF9800",
    "BiLSTM"       : "#9C27B0",
    "Transformer"  : "#00BCD4",
}

def load_model(name):
    path_pkl  = os.path.join(MODELS_DIR, f"{name}.pkl")
    path_keras = os.path.join(MODELS_DIR, f"{name}.keras")
    if os.path.exists(path_pkl):
        return "sklearn", joblib.load(path_pkl)
    elif os.path.exists(path_keras):
        return "keras", keras.models.load_model(path_keras)
    return None, None

MODEL_FILES = {
    "XGBoost"      : "xgboost",
    "Random Forest": "random_forest",
    "LightGBM"     : "lightgbm",
    "1D CNN"       : "cnn",
    "BiLSTM"       : "bilstm",
    "Transformer"  : "transformer",
}

all_results = []
all_probas  = {}
all_preds   = {}

for display_name, fname in MODEL_FILES.items():
    kind, model = load_model(fname)
    if model is None:
        print(f"  [SKIP] {display_name} — model file not found")
        continue
    print(f"  Evaluating {display_name} ...", end=" ")
    if kind == "sklearn":
        proba = model.predict_proba(X_test)[:, 1]
    else:
        proba = model.predict(X_test, verbose=0).ravel()
    pred = (proba >= 0.5).astype(int)
    all_probas[display_name] = proba
    all_preds[display_name]  = pred
    row = {
        "Model"    : display_name,
        "Accuracy" : round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4),
        "Recall"   : round(recall_score(y_test, pred), 4),
        "F1"       : round(f1_score(y_test, pred), 4),
        "AUC_ROC"  : round(roc_auc_score(y_test, proba), 4),
        "AUC_PR"   : round(average_precision_score(y_test, proba), 4),
        "MCC"      : round(matthews_corrcoef(y_test, pred), 4),
    }
    all_results.append(row)
    print(f"F1={row['F1']}  AUC={row['AUC_ROC']}")

df_metrics = pd.DataFrame(all_results)
df_metrics.to_csv(os.path.join(RESULTS_DIR, "metrics_all.csv"), index=False)
print(f"\n[Saved] metrics_all.csv")
print(df_metrics.to_string(index=False))

# ── Confusion matrices ────────────────────────────────────────
n_models = len(all_preds)
ncols = 3
nrows = (n_models + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(15, 5 * nrows))
axes = axes.flatten()
for i, (name, pred) in enumerate(all_preds.items()):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[i],
                xticklabels=["Phishing (0)", "Legitimate (1)"],
                yticklabels=["Phishing (0)", "Legitimate (1)"])
    axes[i].set_title(f"{name}\nF1={all_results[i]['F1']}", fontweight="bold")
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("Actual")
for j in range(i+1, len(axes)):
    axes[j].set_visible(False)
plt.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "eval_confusion_matrices.png"), dpi=150)
plt.close()
print("[Saved] eval_confusion_matrices.png")

# ── Combined ROC curve ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
for name, proba in all_probas.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})",
            color=COLORS.get(name, "gray"), linewidth=2)
ax.plot([0,1],[0,1],"k--", linewidth=1, label="Random")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
ax.legend(fontsize=9, loc="lower right")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "eval_roc_curves.png"), dpi=150)
plt.close()
print("[Saved] eval_roc_curves.png")

# ── Combined PR curve ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
for name, proba in all_probas.items():
    p, r, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    ax.plot(r, p, label=f"{name} (AP={ap:.4f})",
            color=COLORS.get(name, "gray"), linewidth=2)
ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("Precision-Recall Curves — All Models", fontsize=14, fontweight="bold")
ax.legend(fontsize=9, loc="lower left")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "eval_pr_curves.png"), dpi=150)
plt.close()
print("[Saved] eval_pr_curves.png")

# ── Comparison bar chart ─────────────────────────────────────
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1", "AUC_ROC", "AUC_PR", "MCC"]
x   = np.arange(len(metrics_to_plot))
w   = 0.12
fig, ax = plt.subplots(figsize=(16, 7))
for i, row in df_metrics.iterrows():
    vals = [row[m] for m in metrics_to_plot]
    bars = ax.bar(x + i * w, vals, w, label=row["Model"],
                  color=COLORS.get(row["Model"], "gray"), edgecolor="white", linewidth=0.5)
ax.set_xticks(x + w * (len(df_metrics)-1) / 2)
ax.set_xticklabels(metrics_to_plot, fontsize=11)
ax.set_ylabel("Score", fontsize=12)
ax.set_ylim(0.75, 1.02)
ax.set_title("Model Comparison — All Metrics", fontsize=14, fontweight="bold")
ax.legend(fontsize=9, loc="lower right")
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "eval_model_comparison.png"), dpi=150)
plt.close()
print("[Saved] eval_model_comparison.png")

print("\nEvaluation complete!")
