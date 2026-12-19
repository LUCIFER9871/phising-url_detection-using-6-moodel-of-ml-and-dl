# PhishGuard AI v2.0 — Universal Phishing Detection & ML/DL Benchmark

A fully functional, offline-safe **Phishing Detection Web Application** and **6-model Machine Learning & Deep Learning Benchmark** built on the **PhiUSIIL Phishing URL Dataset** (UCI ML Repository).

Designed for **all users** — everyday people checking suspicious SMS/email/WhatsApp links, students learning URL security, IT admins / SOC analysts scanning URL batches, and ML researchers inspecting benchmarks & SHAP explainability.

---

## Quick Start (One Click on Windows)

Double-click **`run_app.bat`**, or run in terminal:

```bash
.\run_app.ps1
```

Or run Streamlit directly:

```bash
python -m streamlit run app.py
```

---

## What Was Fixed & Upgraded in v2.0

Testing the original project uncovered several critical issues that have now been fixed:

1. **Fixed Inverted Dataset Labels (`0` vs `1`):**
   - In the official UCI PhiUSIIL dataset, **`label = 0` is PHISHING (42.8%)** and **`label = 1` is LEGITIMATE (57.2%)**.
   - The original `app.py`, `01_eda.py`, `05_evaluate.py`, and `README.md` treated them backwards — causing the old scanner to label real phishing URLs as *Safe* and legitimate sites as *Phishing*.
   - All inference now correctly computes `P(Phishing) = 1 - P(Legitimate)`.
2. **Replaced Broken Custom URL Scanner:**
   - The old custom URL mode copied `demo_samples[0]` and overwrote only 4 indices (two of which pointed to the **wrong columns**: index `7` is `TLDLength`, not `NoOfSubDomain`, and index `8` is `NoOfSubDomain`, not `HasObfuscation`).
   - Replaced with **`url_analyzer.py`**, a real-time, 100% offline, zero-network URL & message analyzer.
3. **Fixed Degenerate 1-Token Transformer Self-Attention (`04_train_dl.py`):**
   - Previously reshaped tabular inputs to `(1, d_model)` (sequence length 1), making softmax attention a constant `1.0`. Now reshapes into `10` tokens (`TRANSFORMER_TOKENS = 10`) for meaningful cross-feature self-attention.
4. **Added OneDrive Cloud-Placeholder Checks:**
   - Added `ensure_file_readable()` in `config.py` so training/evaluation scripts give a clear message if `PhiUSIIL_Phishing_URL_Dataset.csv` or `models/splits.npz` are cloud-only OneDrive stubs.
5. **Upgraded UX for Every User:**
   - Works in both **light and dark mode** with embedded SVG branding (no external icon CDN).
   - **Lazy TensorFlow loading** so the app opens immediately.
   - Added **SMS/Email/WhatsApp message link extraction**, **URL Anatomy Visualizer**, **Bulk/Batch CSV & TXT Scanner**, **defanged blocklist export**, **JSON/TXT/CSV reports**, **session scan history**, **Phishing Safety Guide**, and **System Health Check**.
   - Updated `requirements.txt` to include `streamlit` and `altair`.

---

## Features Overview

1. **🔍 Quick Link & Message Scanner** — Paste any URL (including bare domains or defanged `hxxps://evil[.]tk` links) or an entire SMS/email/WhatsApp message. Instant 0–100 Risk Score, Safety Score, plain-English findings, URL Anatomy Breakdown, actionable advice, defanged copy, and downloadable JSON/TXT reports.
2. **🧪 Bulk / Batch Scanner** — Paste lists or upload `.csv` / `.txt` files. Summary KPIs, interactive verdict distribution chart, search/filter controls, CSV/JSON reports, and defanged blocklist export.
3. **🤖 6-Model Benchmark Lab** — Run **XGBoost, Random Forest, LightGBM, 1D CNN, BiLSTM, and Transformer** on 100 real PhiUSIIL samples with full 50-feature vectors, ensemble verdict, side-by-side comparison with the Offline URL-Only Analyzer, and a **Full 100-Sample Live Audit**.
4. **📊 Metrics & Evaluation** — Test leaderboard across 47,159 unseen URLs (with training times), interactive Altair charts, ROC/PR curves, and confusion matrices.
5. **🧠 Explainability & EDA** — SHAP Beeswarm & Top-20 Bar charts for all 6 models, class distribution, KDE distributions, correlation heatmap, and searchable 50-feature statistics table.
6. **🎓 Safety Guide & System Info** — Plain-English phishing-spotting guide, "Already Clicked?" checklist, architecture overview, and live component health diagnostics.

---

## Benchmark Leaderboard (47,159 Held-out Test Samples)

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC | AUC-PR | MCC | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 11.7 s |
| **XGBoost** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 15.0 s |
| **Random Forest** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 21.3 s |
| **Transformer** | 1.0000 | 0.9999 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9999 | 3.5 min |
| **BiLSTM** | 0.9999 | 0.9999 | 0.9999 | 0.9999 | 1.0000 | 1.0000 | 0.9997 | 53.0 min |
| **1D CNN** | 0.9993 | 0.9997 | 0.9991 | 0.9994 | 1.0000 | 1.0000 | 0.9986 | 5.8 min |

> **Dataset label convention:** `label = 0` = **Phishing (42.8%)**, `label = 1` = **Legitimate (57.2%)**.  
> Note: Near-perfect PhiUSIIL scores rely heavily on webpage HTML/DOM features and `URLSimilarityIndex`, which are not available from a URL string alone without visiting the page. For arbitrary links, PhishGuard AI v2.0 uses its offline `url_analyzer.py` engine for instant, zero-risk analysis.

---

## Project Structure

```text
phishing/
├── app.py                              # PhishGuard AI v2.0 Streamlit Web App
├── url_analyzer.py                     # Real-time offline URL & message analyzer
├── config.py                           # Central config, verified labels & helpers
├── requirements.txt                    # Python dependencies
├── run_app.bat / run_app.ps1           # One-click Windows launchers
├── 01_eda.py                           # Exploratory Data Analysis (fixed labels)
├── 02_preprocessing.py                 # Scaling & stratified 70/10/20 splits
├── 03_train_ml.py                      # XGBoost, Random Forest, LightGBM
├── 04_train_dl.py                      # 1D CNN, BiLSTM, multi-token Transformer
├── 05_evaluate.py                      # Evaluation metrics & plots (fixed labels)
├── 06_explainability.py                # SHAP feature importance & beeswarm
├── tests/test_phishguard.py            # Automated unit & integration tests
├── models/                             # Saved models (.pkl, .keras, .npz)
└── results/                            # Metrics CSVs and evaluation plots
```

---

## Running Automated Tests

```bash
python -m unittest discover -s tests -v
```

---

## Retraining Pipeline Note (OneDrive Users)

If this repository lives inside OneDrive, ensure `PhiUSIIL_Phishing_URL_Dataset.csv` and `models/splits.npz` are downloaded locally (*Right-click → Always keep on this device*) before running:

```bash
python 01_eda.py
python 02_preprocessing.py
python 03_train_ml.py
python 04_train_dl.py
python 05_evaluate.py
python 06_explainability.py
```
