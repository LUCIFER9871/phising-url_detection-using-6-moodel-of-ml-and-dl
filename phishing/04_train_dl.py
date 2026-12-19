"""
04_train_dl.py -- Train 1D CNN, BiLSTM, and Transformer classifiers using Keras.
"""
import numpy as np
import os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (DATA_NPZ, MODELS_DIR, RESULTS_DIR,
                    DL_BATCH_SIZE, DL_EPOCHS, DL_PATIENCE, DL_LR,
                    CNN_FILTERS, CNN_KERNEL, LSTM_UNITS,
                    TRANSFORMER_HEADS, TRANSFORMER_D_MODEL, TRANSFORMER_TOKENS,
                    TRANSFORMER_DFF, TRANSFORMER_DROPOUT, RANDOM_SEED,
                    ensure_file_readable)

import tensorflow as tf
tf.random.set_seed(RANDOM_SEED)
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score,
                              matthews_corrcoef)
import pandas as pd

print("=" * 60)
print("  DL Model Training  (1D CNN | BiLSTM | Transformer)")
print("=" * 60)

# Load splits
ensure_file_readable(DATA_NPZ, "preprocessed splits.npz")
data = np.load(DATA_NPZ, allow_pickle=True)
X_train, y_train = data["X_train"], data["y_train"]
X_val,   y_val   = data["X_val"],   data["y_val"]
X_test,  y_test  = data["X_test"],  data["y_test"]
n_features = X_train.shape[1]

# Reshape for 1D models: (samples, time_steps=1, features)
X_train_3d = X_train[:, np.newaxis, :]   # (N, 1, F)
X_val_3d   = X_val[:, np.newaxis, :]
X_test_3d  = X_test[:, np.newaxis, :]

print(f"Train {X_train.shape} | Val {X_val.shape} | Test {X_test.shape}")
print(f"3-D shape for DL: {X_train_3d.shape}")

def get_callbacks(name):
    return [
        callbacks.EarlyStopping(patience=DL_PATIENCE, restore_best_weights=True,
                                monitor="val_loss", verbose=0),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3,
                                    min_lr=1e-6, verbose=0),
        callbacks.ModelCheckpoint(os.path.join(MODELS_DIR, f"{name}.keras"),
                                  save_best_only=True, monitor="val_loss", verbose=0),
    ]

def evaluate(name, model, X, y):
    proba = model.predict(X, verbose=0).ravel()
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

# ── 1D CNN ───────────────────────────────────────────────────
print("\n[1/3] Building 1D CNN ...")
inp = keras.Input(shape=(n_features,))
x = layers.Reshape((n_features, 1))(inp)
x = layers.Conv1D(CNN_FILTERS[0], CNN_KERNEL, padding="same", activation="relu")(x)
x = layers.BatchNormalization()(x)
x = layers.Conv1D(CNN_FILTERS[1], CNN_KERNEL, padding="same", activation="relu")(x)
x = layers.BatchNormalization()(x)
x = layers.GlobalMaxPooling1D()(x)
x = layers.Dense(64, activation="relu")(x)
x = layers.Dropout(0.3)(x)
out = layers.Dense(1, activation="sigmoid")(x)
cnn_model = keras.Model(inp, out, name="1D_CNN")
cnn_model.compile(optimizer=keras.optimizers.Adam(DL_LR),
                  loss="binary_crossentropy", metrics=["accuracy"])
cnn_model.summary(print_fn=lambda s: None)

t0 = time.time()
hist = cnn_model.fit(X_train, y_train, validation_data=(X_val, y_val),
                     epochs=DL_EPOCHS, batch_size=DL_BATCH_SIZE,
                     callbacks=get_callbacks("cnn"), verbose=1)
elapsed = time.time() - t0
print(f"      Done in {elapsed:.1f}s  (epochs={len(hist.history['loss'])})")
row = evaluate("1D CNN", cnn_model, X_test, y_test)
row["Train_Time_s"] = round(elapsed, 1)
results.append(row)
print(f"      Test F1={row['F1']}  AUC={row['AUC_ROC']}")

# ── BiLSTM ───────────────────────────────────────────────────
print("\n[2/3] Building BiLSTM ...")
inp = keras.Input(shape=(n_features,))
x = layers.Reshape((n_features, 1))(inp)
x = layers.Bidirectional(layers.LSTM(LSTM_UNITS[0], return_sequences=True))(x)
x = layers.Bidirectional(layers.LSTM(LSTM_UNITS[1]))(x)
x = layers.Dense(32, activation="relu")(x)
x = layers.Dropout(0.3)(x)
out = layers.Dense(1, activation="sigmoid")(x)
bilstm_model = keras.Model(inp, out, name="BiLSTM")
bilstm_model.compile(optimizer=keras.optimizers.Adam(DL_LR),
                     loss="binary_crossentropy", metrics=["accuracy"])

t0 = time.time()
hist = bilstm_model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=DL_EPOCHS, batch_size=DL_BATCH_SIZE,
                        callbacks=get_callbacks("bilstm"), verbose=1)
elapsed = time.time() - t0
print(f"      Done in {elapsed:.1f}s  (epochs={len(hist.history['loss'])})")
row = evaluate("BiLSTM", bilstm_model, X_test, y_test)
row["Train_Time_s"] = round(elapsed, 1)
results.append(row)
print(f"      Test F1={row['F1']}  AUC={row['AUC_ROC']}")

# ── Transformer (multi-token feature-group self-attention) ────
print("\n[3/3] Building Transformer ...")
d_model = TRANSFORMER_D_MODEL
n_tokens = TRANSFORMER_TOKENS

inp = keras.Input(shape=(n_features,))
# Project tabular features into `n_tokens` tokens of size `d_model` so self-attention
# genuinely learns cross-feature-group interactions (fixing the old degenerate 1-token reshape).
x = layers.Dense(n_tokens * d_model, activation="gelu")(inp)
x = layers.Reshape((n_tokens, d_model))(x)   # (batch, n_tokens, d_model)

# Multi-head self-attention across tokens
attn_out = layers.MultiHeadAttention(
    num_heads=TRANSFORMER_HEADS, key_dim=d_model // TRANSFORMER_HEADS,
    dropout=TRANSFORMER_DROPOUT)(x, x)
x = layers.Add()([x, attn_out])
x = layers.LayerNormalization()(x)

# Feed-forward block
ffn = layers.Dense(TRANSFORMER_DFF, activation="relu")(x)
ffn = layers.Dense(d_model)(ffn)
x = layers.Add()([x, ffn])
x = layers.LayerNormalization()(x)

x = layers.GlobalAveragePooling1D()(x)
x = layers.Dense(64, activation="relu")(x)
x = layers.Dropout(0.3)(x)
out = layers.Dense(1, activation="sigmoid")(x)
transformer_model = keras.Model(inp, out, name="Transformer")
transformer_model.compile(optimizer=keras.optimizers.Adam(DL_LR),
                           loss="binary_crossentropy", metrics=["accuracy"])

t0 = time.time()
hist = transformer_model.fit(X_train, y_train, validation_data=(X_val, y_val),
                              epochs=DL_EPOCHS, batch_size=DL_BATCH_SIZE,
                              callbacks=get_callbacks("transformer"), verbose=1)
elapsed = time.time() - t0
print(f"      Done in {elapsed:.1f}s  (epochs={len(hist.history['loss'])})")
row = evaluate("Transformer", transformer_model, X_test, y_test)
row["Train_Time_s"] = round(elapsed, 1)
results.append(row)
print(f"      Test F1={row['F1']}  AUC={row['AUC_ROC']}")

# Save metrics
df_res = pd.DataFrame(results)
metrics_path = os.path.join(RESULTS_DIR, "metrics_dl.csv")
df_res.to_csv(metrics_path, index=False)
print(f"\n[Saved] {metrics_path}")
print("\nDL Results:\n", df_res.to_string(index=False))
print("\nDL training complete!")
