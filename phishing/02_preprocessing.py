"""
02_preprocessing.py -- Feature engineering, scaling, and stratified splits.
Saves splits.npz and scaler.pkl for reuse by all training scripts.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib, os, sys, warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (DATA_PATH, MODELS_DIR, DATA_NPZ, SCALER_PATH,
                    DROP_COLS, TARGET_COL, TEST_SIZE, VAL_SIZE, RANDOM_SEED,
                    LEGIT_LABEL, PHISHING_LABEL, ensure_file_readable)

print("=" * 60)
print("  Pre-processing")
print("=" * 60)

np.random.seed(RANDOM_SEED)

# Load
ensure_file_readable(DATA_PATH, "PhiUSIIL CSV dataset")
df = pd.read_csv(DATA_PATH)
print(f"Loaded : {df.shape}")

# Drop non-numeric / identifier columns (only those that exist)
to_drop = [c for c in DROP_COLS if c in df.columns]
df.drop(columns=to_drop, inplace=True)
print(f"After drop: {df.shape}")

# Features / target
X = df.drop(columns=[TARGET_COL]).values.astype(np.float32)
y = df[TARGET_COL].values.astype(np.int32)
feature_names = df.drop(columns=[TARGET_COL]).columns.tolist()
print(f"Features: {X.shape[1]}  |  Legitimate (1): {(y == LEGIT_LABEL).mean()*100:.1f}%  |  Phishing (0): {(y == PHISHING_LABEL).mean()*100:.1f}%")

# Stratified splits: 70 / 10 / 20
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED)

# Val = VAL_SIZE / (1 - TEST_SIZE) of temp
val_frac = VAL_SIZE / (1 - TEST_SIZE)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=val_frac, stratify=y_temp, random_state=RANDOM_SEED)

print(f"\nTrain : {X_train.shape}  |  positive {y_train.mean()*100:.1f}%")
print(f"Val   : {X_val.shape}   |  positive {y_val.mean()*100:.1f}%")
print(f"Test  : {X_test.shape}  |  positive {y_test.mean()*100:.1f}%")

# Scale — fit only on train
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val   = scaler.transform(X_val).astype(np.float32)
X_test  = scaler.transform(X_test).astype(np.float32)

# Save
joblib.dump(scaler, SCALER_PATH)
print(f"\n[Saved] scaler  -> {SCALER_PATH}")

np.savez_compressed(DATA_NPZ,
    X_train=X_train, X_val=X_val, X_test=X_test,
    y_train=y_train, y_val=y_val, y_test=y_test,
    feature_names=np.array(feature_names))
print(f"[Saved] splits  -> {DATA_NPZ}")
print("\nPre-processing complete!")
