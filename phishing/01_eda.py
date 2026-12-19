"""
01_eda.py -- Exploratory Data Analysis for PhiUSIIL Phishing URL Dataset
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os, warnings
warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DATA_PATH, RESULTS_DIR, DROP_COLS, TARGET_COL,
    PHISHING_LABEL, LEGIT_LABEL, ensure_file_readable,
)

print("=" * 60)
print("  Exploratory Data Analysis")
print("=" * 60)

ensure_file_readable(DATA_PATH, "PhiUSIIL CSV dataset")
df = pd.read_csv(DATA_PATH)
print(f"\nDataset shape : {df.shape}")
print(f"Missing values: {df.isnull().sum().sum()}")
counts = df[TARGET_COL].value_counts().sort_index()
print(f"\nLabel distribution (0=Phishing, 1=Legitimate):\n{counts}")
print(f"Class balance  : {(df[TARGET_COL] == LEGIT_LABEL).mean()*100:.1f}% legitimate | {(df[TARGET_COL] == PHISHING_LABEL).mean()*100:.1f}% phishing")

num_cols = df.select_dtypes(include="number").columns.tolist()
num_cols = [c for c in num_cols if c != TARGET_COL]
print(f"\nNumeric features: {len(num_cols)}")

# 1. Class distribution (sorted by label index: 0=Phishing, 1=Legitimate)
fig, ax = plt.subplots(figsize=(5, 4))
counts = df[TARGET_COL].value_counts().sort_index()
bars = ax.bar(["Phishing (0)", "Legitimate (1)"],
               [counts.get(PHISHING_LABEL, 0), counts.get(LEGIT_LABEL, 0)],
               color=["#F44336", "#2196F3"], edgecolor="black", width=0.5)
for bar, v in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
            f"{v:,}", ha="center", va="bottom", fontweight="bold")
ax.set_title("Class Distribution", fontsize=14, fontweight="bold")
ax.set_ylabel("Count")
ax.set_ylim(0, max(counts.values) * 1.15)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "eda_class_distribution.png"), dpi=150)
plt.close()
print("\n[Saved] eda_class_distribution.png")

# 2. Correlation heatmap (top 30 features by variance)
top_feats = df[num_cols].var().nlargest(30).index.tolist()
corr = df[top_feats].corr()
fig, ax = plt.subplots(figsize=(14, 12))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
            linewidths=0.3, ax=ax, annot=False, square=True)
ax.set_title("Feature Correlation Heatmap (Top-30 by Variance)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "eda_correlation_heatmap.png"), dpi=150)
plt.close()
print("[Saved] eda_correlation_heatmap.png")

# 3. KDE / histogram distributions for top-12 most discriminative features
corr_with_label = df[num_cols + [TARGET_COL]].corr()[TARGET_COL].drop(TARGET_COL)
top12 = corr_with_label.abs().nlargest(12).index.tolist()
fig, axes = plt.subplots(3, 4, figsize=(18, 12))
axes = axes.flatten()
for i, feat in enumerate(top12):
    ax = axes[i]
    n_unique = df[feat].nunique()
    for label_val, color, lname in [(PHISHING_LABEL, "#F44336", "Phishing (0)"), (LEGIT_LABEL, "#2196F3", "Legitimate (1)")]:
        subset = df[df[TARGET_COL] == label_val][feat]
        if n_unique <= 5:
            # Binary / low-cardinality: use bar chart
            vc = subset.value_counts(normalize=True).sort_index()
            ax.bar([str(v) for v in vc.index], vc.values,
                   alpha=0.6, color=color, label=lname, edgecolor="white")
        else:
            try:
                subset.plot(kind="kde", ax=ax, label=lname, color=color, linewidth=2)
            except Exception:
                subset.plot(kind="hist", ax=ax, label=lname, color=color,
                            bins=30, alpha=0.5, density=True)
    ax.set_title(feat, fontsize=9, fontweight="bold")
    ax.set_xlabel("")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
plt.suptitle("Feature KDE Distributions by Class", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "eda_feature_kde.png"), dpi=150, bbox_inches="tight")
plt.close()
print("[Saved] eda_feature_kde.png")

# 4. Summary statistics
stats = df[num_cols].describe().T
stats["skew"]     = df[num_cols].skew()
stats["kurtosis"] = df[num_cols].kurtosis()
stats.to_csv(os.path.join(RESULTS_DIR, "eda_statistics.csv"))
print("[Saved] eda_statistics.csv")

print("\nEDA complete!")
