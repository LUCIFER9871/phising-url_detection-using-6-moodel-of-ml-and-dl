"""
06_explainability.py -- SHAP feature importance for all 6 models.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib, os, sys, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (DATA_NPZ, MODELS_DIR, RESULTS_DIR,
                    SHAP_ML_SAMPLE, SHAP_DL_SAMPLE, ensure_file_readable)

import shap
from tensorflow import keras

print("=" * 60)
print("  SHAP Explainability")
print("=" * 60)

ensure_file_readable(DATA_NPZ, "preprocessed splits.npz")
data = np.load(DATA_NPZ, allow_pickle=True)
X_test        = data["X_test"]
feature_names = data["feature_names"].tolist()

np.random.seed(42)
idx_ml = np.random.choice(len(X_test), SHAP_ML_SAMPLE, replace=False)
idx_dl = np.random.choice(len(X_test), SHAP_DL_SAMPLE, replace=False)
X_ml   = X_test[idx_ml]
X_dl   = X_test[idx_dl]
bg_dl  = X_test[:100]   # small background for KernelExplainer

def save_summary(shap_values, X_sample, fname, title, feature_names):
    fig, ax = plt.subplots(figsize=(10, 8))
    # beeswarm / summary plot
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                      show=False, max_display=20, plot_type="dot")
    plt.title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, fname), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {fname}")

def save_bar(shap_values, fname, title, feature_names):
    sv = np.array(shap_values)
    # Handle 3D arrays (n_samples, n_features, n_classes) — take class-1 slice
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    mean_abs = np.abs(sv).mean(axis=0)
    top_idx  = np.argsort(mean_abs)[::-1][:20]
    feature_names = list(feature_names)          # ensure plain Python list
    top_feat = [feature_names[int(i)] for i in top_idx]
    top_vals = mean_abs[top_idx]
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(top_feat)))
    ax.barh(range(len(top_feat)), top_vals[::-1], color=colors[::-1])
    ax.set_yticks(range(len(top_feat)))
    ax.set_yticklabels(top_feat[::-1], fontsize=9)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, fname), dpi=150)
    plt.close()
    print(f"  [Saved] {fname}")

# ── Tree models ──────────────────────────────────────────────
for name, fname in [("XGBoost","xgboost"), ("Random Forest","random_forest"), ("LightGBM","lightgbm")]:
    pkl = os.path.join(MODELS_DIR, f"{fname}.pkl")
    if not os.path.exists(pkl):
        print(f"  [SKIP] {name}")
        continue
    print(f"\nSHAP for {name} ...")
    model  = joblib.load(pkl)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_ml)
    # Handle list (older SHAP) or 3D array (newer SHAP) for binary classifiers
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.array(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]   # take class-1 slice
    safe = name.replace(" ", "_")
    save_summary(sv, X_ml, f"shap_{safe}_beeswarm.png",
                 f"SHAP Beeswarm — {name}", feature_names)
    save_bar(sv, f"shap_{safe}_bar.png",
             f"SHAP Top-20 Features — {name}", feature_names)

# ── Keras / DL models ────────────────────────────────────────
for name, fname in [("1D CNN","cnn"), ("BiLSTM","bilstm"), ("Transformer","transformer")]:
    kpath = os.path.join(MODELS_DIR, f"{fname}.keras")
    if not os.path.exists(kpath):
        print(f"  [SKIP] {name}")
        continue
    print(f"\nSHAP for {name} (KernelExplainer, {SHAP_DL_SAMPLE} samples — may take a few minutes) ...")
    model = keras.models.load_model(kpath)
    pred_fn = lambda x: model.predict(x.astype(np.float32), verbose=0).ravel()
    explainer = shap.KernelExplainer(pred_fn, shap.sample(bg_dl, 50))
    sv = explainer.shap_values(X_dl, nsamples=100, l1_reg="num_features(10)")
    sv = np.array(sv)
    if sv.ndim == 3:
        sv = sv[0]
    safe = name.replace(" ", "_")
    save_summary(sv, X_dl, f"shap_{safe}_beeswarm.png",
                 f"SHAP Beeswarm — {name}", feature_names)
    save_bar(sv, f"shap_{safe}_bar.png",
             f"SHAP Top-20 Features — {name}", feature_names)

print("\nExplainability complete!")
