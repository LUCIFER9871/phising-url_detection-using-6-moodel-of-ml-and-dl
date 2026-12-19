"""
config.py -- Central configuration, verified label semantics, and hyperparameters
for PhishGuard AI (PhiUSIIL Phishing URL Dataset, UCI ML Repository).
"""

import os

# Paths
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "PhiUSIIL_Phishing_URL_Dataset.csv")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATA_NPZ    = os.path.join(MODELS_DIR, "splits.npz")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Verified PhiUSIIL UCI Dataset Label Convention:
#   label == 0  -->  PHISHING   (100,945 rows, 42.8%)
#   label == 1  -->  LEGITIMATE (134,850 rows, 57.2%)
PHISHING_LABEL = 0
LEGIT_LABEL    = 1
LABEL_MAP = {
    PHISHING_LABEL: "Phishing",
    LEGIT_LABEL:    "Legitimate",
}

# Verified 50 numeric feature columns matching scaler.pkl & PhiUSIIL schema
FEATURE_NAMES = [
    "URLLength", "DomainLength", "IsDomainIP", "URLSimilarityIndex",
    "CharContinuationRate", "TLDLegitimateProb", "URLCharProb", "TLDLength",
    "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS",
    "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
    "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
    "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup",
    "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
    "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
    "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef",
    "NoOfEmptyRef", "NoOfExternalRef",
]

# Reproducibility
RANDOM_SEED = 42

# Split ratios
TEST_SIZE = 0.20
VAL_SIZE  = 0.10

# Columns to drop before numeric modeling
DROP_COLS  = ["FILENAME", "URL", "Domain", "TLD", "Title"]
TARGET_COL = "label"

# ML hyper-parameters
XGB_PARAMS = dict(
    n_estimators=500, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric="logloss", random_state=RANDOM_SEED, n_jobs=-1,
)

RF_PARAMS = dict(
    n_estimators=300, max_depth=20, min_samples_split=4,
    min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_SEED,
)

LGB_PARAMS = dict(
    n_estimators=500, num_leaves=63, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
)

# DL hyper-parameters
DL_BATCH_SIZE = 512
DL_EPOCHS     = 50
DL_PATIENCE   = 5
DL_LR         = 1e-3

CNN_FILTERS   = [64, 128]
CNN_KERNEL    = 3
LSTM_UNITS    = [64, 32]
TRANSFORMER_HEADS   = 4
TRANSFORMER_D_MODEL = 64
TRANSFORMER_TOKENS  = 10   # Reshape 50 features into 10 meaningful tokens for real attention
TRANSFORMER_DFF     = 128
TRANSFORMER_DROPOUT = 0.1

# SHAP
SHAP_ML_SAMPLE = 2000
SHAP_DL_SAMPLE = 200


def ensure_file_readable(path: str, friendly_name: str = "dataset") -> None:
    """Raise a clear message if a file is missing or is an undownloaded OneDrive stub."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {friendly_name}: {path}")
    try:
        with open(path, "rb") as f:
            f.read(16)
    except OSError as exc:
        raise OSError(
            f"Cannot read {friendly_name} at '{path}' ({exc}). "
            "If this folder is inside OneDrive, right-click the file and choose "
            "'Always keep on this device' so it downloads locally before running training scripts."
        ) from exc
