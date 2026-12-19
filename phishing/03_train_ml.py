"""
03_train_ml.py -- Train XGBoost, Random Forest, and LightGBM classifiers.
"""
import numpy as np
import joblib, os, sys, time, warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (DATA_NPZ, MODELS_DIR, RESULTS_DIR, RANDOM_SEED,
                    XGB_PARAMS, RF_PARAMS, LGB_PARAMS, ensure_file_readable)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score,
                              matthews_corrcoef)
import xgboost as xgb
import lightgbm as lgb
import pandas as pd

print("=" * 60)
print("  ML Model Training  (XGBoost | Random Forest | LightGBM)")
print("=" * 60)

# Load splits
ensure_file_readable(DATA_NPZ, "preprocessed splits.npz")
data = np.load(DATA_NPZ, allow_pickle=True)
X_train, y_train = data["X_train"], data["y_train"]
X_val,   y_val   = data["X_val"],   data["y_val"]
X_test,  y_test  = data["X_test"],  data["y_test"]
feature_names = data["feature_names"].tolist()
print(f"Train {X_train.shape} | Val {X_val.shape} | Test {X_test.shape}")

def evaluate(name, model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred  = (proba >= 0.5).astype(int)
    return {
        "Model"    : name,
        "Accuracy" : round(accuracy_score(y, pred), 4),
        "Precision": round(precision_score(y, pred), 4),
        "Recall"   : round(recall_score(y, pred), 4),
        "F1"       : round(f1_score(y, pred), 4),
        "AUC_ROC"  : round(roc_auc_score(y, proba), 4),
        "AUC_PR"   : round(average_precision_score(y, proba), 4),
        "MCC"      : round(matthews_corrcoef(y, pred), 4),
    }

results = []

# ── XGBoost ─────────────────────────────────────────────────
print("\n[1/3] Training XGBoost ...")
t0 = time.time()
xgb_model = xgb.XGBClassifier(**XGB_PARAMS)
xgb_model.fit(X_train, y_train,
               eval_set=[(X_val, y_val)],
               verbose=False)
elapsed = time.time() - t0
print(f"      Done in {elapsed:.1f}s")
joblib.dump(xgb_model, os.path.join(MODELS_DIR, "xgboost.pkl"))
row = evaluate("XGBoost", xgb_model, X_test, y_test)
row["Train_Time_s"] = round(elapsed, 1)
results.append(row)
print(f"      Test F1={row['F1']}  AUC={row['AUC_ROC']}")

# ── Random Forest ────────────────────────────────────────────
print("\n[2/3] Training Random Forest ...")
t0 = time.time()
rf_model = RandomForestClassifier(**RF_PARAMS)
rf_model.fit(X_train, y_train)
elapsed = time.time() - t0
print(f"      Done in {elapsed:.1f}s")
joblib.dump(rf_model, os.path.join(MODELS_DIR, "random_forest.pkl"))
row = evaluate("Random Forest", rf_model, X_test, y_test)
row["Train_Time_s"] = round(elapsed, 1)
results.append(row)
print(f"      Test F1={row['F1']}  AUC={row['AUC_ROC']}")

# ── LightGBM ─────────────────────────────────────────────────
print("\n[3/3] Training LightGBM ...")
t0 = time.time()
lgb_model = lgb.LGBMClassifier(**LGB_PARAMS)
lgb_model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50, verbose=False),
                         lgb.log_evaluation(-1)])
elapsed = time.time() - t0
print(f"      Done in {elapsed:.1f}s")
joblib.dump(lgb_model, os.path.join(MODELS_DIR, "lightgbm.pkl"))
row = evaluate("LightGBM", lgb_model, X_test, y_test)
row["Train_Time_s"] = round(elapsed, 1)
results.append(row)
print(f"      Test F1={row['F1']}  AUC={row['AUC_ROC']}")

# Save metrics
df_res = pd.DataFrame(results)
metrics_path = os.path.join(RESULTS_DIR, "metrics_ml.csv")
df_res.to_csv(metrics_path, index=False)
print(f"\n[Saved] {metrics_path}")
print("\nML Results:\n", df_res.to_string(index=False))
print("\nML training complete!")
