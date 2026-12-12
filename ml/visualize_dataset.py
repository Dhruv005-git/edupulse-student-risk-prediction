"""
Generate dataset visualizations for EduPulse.
Run from project root:
    python ml/visualize_dataset.py
Requires: pandas, numpy, matplotlib, seaborn
Outputs are saved to ml/artifacts/visualizations/.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student-por.csv"
OUT_DIR = ROOT / "artifacts" / "visualizations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}. Place student-por.csv in ml/data/."
    )

df = pd.read_csv(DATA_PATH, sep=";")
df["risk"] = (df["G3"] < 10).astype(int)
df["risk_label"] = df["risk"].map({0: "Not at risk", 1: "At risk"})

sns.set_theme(style="whitegrid", context="notebook")

# 1. Class distribution
counts = df["risk_label"].value_counts().reindex(["Not at risk", "At risk"])
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(counts.index, counts.values)
ax.set_title("Student Academic Risk: Class Distribution")
ax.set_ylabel("Number of students")
ax.set_xlabel("Target class (G3 < 10 = At risk)")
for bar, count in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4, str(count),
            ha="center", va="bottom", fontweight="bold")
ax.set_ylim(0, max(counts.values) * 1.15)
fig.tight_layout()
fig.savefig(OUT_DIR / "class_distribution.png", dpi=180)
plt.close(fig)

# 2. Numeric feature distributions
numeric_features = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "absences"]
fig, axes = plt.subplots(3, 3, figsize=(13, 10))
axes = axes.flatten()
for ax, feature in zip(axes, numeric_features):
    sns.histplot(data=df, x=feature, bins="auto", kde=(df[feature].nunique() > 8),
                 ax=ax, color=None)
    ax.set_title(f"Distribution of {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Count")
for ax in axes[len(numeric_features):]:
    ax.axis("off")
fig.suptitle("Distribution of Selected Student Features", y=1.01, fontsize=15)
fig.tight_layout()
fig.savefig(OUT_DIR / "feature_distributions.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 3. Risk rate by study time
study_risk = df.groupby("studytime", observed=False)["risk"].agg(["mean", "count"]).reset_index()
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(study_risk["studytime"].astype(str), study_risk["mean"] * 100)
ax.set_title("Observed At-Risk Rate by Weekly Study-Time Category")
ax.set_xlabel("Study time category (source dataset encoding)")
ax.set_ylabel("At-risk records (%)")
for bar, n in zip(bars, study_risk["count"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f"n={n}", ha="center", va="bottom", fontsize=8)
ax.set_ylim(0, min(100, max(study_risk["mean"] * 100) * 1.25 + 5))
fig.tight_layout()
fig.savefig(OUT_DIR / "risk_by_studytime.png", dpi=180)
plt.close(fig)

# 4. Risk rate by past failures
fail_risk = df.groupby("failures", observed=False)["risk"].agg(["mean", "count"]).reset_index()
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(fail_risk["failures"].astype(str), fail_risk["mean"] * 100)
ax.set_title("Observed At-Risk Rate by Past Class Failures")
ax.set_xlabel("Past failures (source dataset encoding)")
ax.set_ylabel("At-risk records (%)")
for bar, n in zip(bars, fail_risk["count"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f"n={n}", ha="center", va="bottom", fontsize=8)
ax.set_ylim(0, min(100, max(fail_risk["mean"] * 100) * 1.25 + 5))
fig.tight_layout()
fig.savefig(OUT_DIR / "risk_by_failures.png", dpi=180)
plt.close(fig)

# 5. Absences vs risk
fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df, x="risk_label", y="absences", ax=ax)
ax.set_title("School Absences by Observed Risk Class")
ax.set_xlabel("Target class")
ax.set_ylabel("Absences")
fig.tight_layout()
fig.savefig(OUT_DIR / "absences_by_risk.png", dpi=180)
plt.close(fig)

# 6. Correlation heatmap: selected numeric fields, includes risk for exploratory association only
corr_cols = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "absences", "G3", "risk"]
corr = df[corr_cols].corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            square=True, linewidths=0.5, ax=ax)
ax.set_title("Correlation Heatmap of Selected Numeric Variables")
fig.tight_layout()
fig.savefig(OUT_DIR / "correlation_heatmap.png", dpi=180)
plt.close(fig)

# Save summary table to CSV for reproducibility and report writing
summary = pd.DataFrame({
    "count": df[["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "absences"]].count(),
    "mean": df[["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "absences"]].mean(),
    "std": df[["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "absences"]].std(),
    "median": df[["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "absences"]].median(),
})
summary.to_csv(OUT_DIR / "feature_summary.csv")
print(f"Saved dataset plots and summary to: {OUT_DIR}")
print("Risk counts:")
print(df["risk_label"].value_counts())
print("\nAt-risk rate by studytime:")
print(study_risk.to_string(index=False))
print("\nAt-risk rate by failures:")
print(fail_risk.to_string(index=False))
