# -*- coding: utf-8 -*-
"""
Liver Disease Prediction and AI-Powered Decision Support
Candidate: Abhijeet Choudhuri | Milestone 1
Cell-wise Python deliverable designed to run like a Jupyter notebook export.

Execution:
    python Abhijeet_Choudhuri_LiverDisease_Milestone1.py

Place the four authoritative data files beside this script. Outputs are written to
Milestone1_Outputs. This analytical prototype is not a medical device and does
not provide diagnosis or treatment advice.
"""

# =============================================================================
# %%
# CELL 1: PROJECT TITLE PAGE
# =============================================================================
PROJECT_NAME = "Liver Disease Prediction and AI-Powered Decision Support"
CANDIDATE_NAME = "Abhijeet Choudhuri"
MILESTONE = "Milestone 1"
OBJECTIVE = (
    "Create a reproducible, quality-checked analytical dataset, explain key "
    "patterns, and build an interpretable baseline Logistic Regression model."
)
DELIVERABLES = [
    "Data validation and integration report", "Cleaned analytical dataset",
    "EDA and statistical visualizations", "Leakage-safe preprocessing pipeline",
    "Baseline Logistic Regression evaluation", "Responsible AI recommendations",
]
print("=" * 88, PROJECT_NAME, CANDIDATE_NAME, MILESTONE, OBJECTIVE,
      *DELIVERABLES, "=" * 88, sep="\n")
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# This submission delivers a traceable baseline workflow for analytical decision
# support. Model outputs are estimates requiring qualified human interpretation.

# =============================================================================
# %%
# CELL 2: EXECUTIVE SUMMARY
# =============================================================================
EXECUTIVE_SUMMARY = """
Business problem: Liver disease can progress with limited early symptoms. A
responsible analytical model may help prioritize records for further review, but
cannot establish diagnosis. The supplied patient table contains demographics,
liver-function measurements and geographic codes; Status is supplied separately.

Scope: validate and join authoritative inputs, assess quality, perform EDA,
engineer clinically interpretable ratios, create an 80:20 stratified split, train
a leakage-safe Logistic Regression baseline, evaluate discrimination and error
trade-offs, and export auditable outputs.

Expected outcome: a reproducible baseline and decision log for later comparison
with advanced models. False negatives receive special attention because a
positive liver-status record incorrectly screened negative could be overlooked.
"""
print(EXECUTIVE_SUMMARY)
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The work emphasizes reproducibility, interpretability, data quality, and safe
# communication rather than presenting a model score as a clinical conclusion.

# =============================================================================
# %%
# CELL 3: IMPORT LIBRARIES
# =============================================================================
# pandas/numpy: tabular manipulation and numerical operations.
# matplotlib/seaborn: reproducible analytical visualizations.
# scikit-learn: split, preprocessing pipelines, Logistic Regression and metrics.
# pathlib/json/warnings: portable paths, structured logs and controlled warnings.
import json
import platform
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import __version__ as sklearn_version
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 180)
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42
print({"python": platform.python_version(), "pandas": pd.__version__,
       "numpy": np.__version__, "sklearn": sklearn_version})
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The selected libraries support an industry-standard, reproducible workflow.

# =============================================================================
# %%
# CELL 4: DATA LOADING
# =============================================================================
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    # Interactive/Jupyter-style execution does not define __file__.
    start = Path.cwd()
    BASE_DIR = next(
        (folder for folder in [start, *start.parents]
         if (folder / "Liver Patient Dataset.csv").exists()),
        start,
    )
OUTPUT_DIR = BASE_DIR / "Milestone1_Outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

FILES = {
    "patients": BASE_DIR / "Liver Patient Dataset.csv",
    "status": BASE_DIR / "Status.xlsx",
    "city": BASE_DIR / "Cityname_statecode.xlsx",
    "state": BASE_DIR / "Statecode_name.xlsx",
}
missing_files = [str(path) for path in FILES.values() if not path.exists()]
if missing_files:
    raise FileNotFoundError("Required files are missing: " + ", ".join(missing_files))

try:
    patients_raw = pd.read_csv(FILES["patients"], encoding="utf-8-sig")
except UnicodeDecodeError:
    try:
        # The supplied CSV is a Windows-encoded text file.
        patients_raw = pd.read_csv(FILES["patients"], encoding="cp1252")
    except UnicodeDecodeError:
        patients_raw = pd.read_csv(FILES["patients"], encoding="latin-1")
status_raw = pd.read_excel(FILES["status"], sheet_name=0, engine="openpyxl")
city_raw = pd.read_excel(FILES["city"], sheet_name=0, engine="openpyxl")
state_raw = pd.read_excel(FILES["state"], sheet_name=0, engine="openpyxl")
raw_tables = {"Patients": patients_raw, "Status": status_raw,
              "City Lookup": city_raw, "State Lookup": state_raw}
for name, frame in raw_tables.items():
    print(f"\n{name}: shape={frame.shape}; columns={len(frame.columns)}")
    print(frame.head())
    print("Random sample:\n", frame.sample(min(3, len(frame)), random_state=RANDOM_STATE))
    print("Memory MB:", round(frame.memory_usage(deep=True).sum() / 1_048_576, 3))
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# All four required sources are loaded independently so their grain and keys can
# be validated before any merge alters row counts.

# =============================================================================
# %%
# CELL 5: DATA DICTIONARY AND DATA UNDERSTANDING
# =============================================================================
def normalize_column(name):
    """Standardize headers while retaining recognizable healthcare terms."""
    return (str(name).strip().replace("/", "_").replace(" ", "_")
            .replace("-", "_").replace("__", "_"))

for frame in (patients_raw, status_raw, city_raw, state_raw):
    frame.columns = [normalize_column(c) for c in frame.columns]

# Map the supplied descriptive headers to concise canonical names used below.
canonical_map = {
    "Age_of_the_patient": "Age",
    "Gender_of_the_patient": "Gender",
    "Total_Bilirubin": "TB",
    "Direct_Bilirubin": "DB",
    "Alkphos_Alkaline_Phosphotase": "Alkphos",
    "Sgpt_Alamine_Aminotransferase": "Sgpt",
    "Sgot_Aspartate_Aminotransferase": "Sgot",
    "Total_Protiens": "TP",
    "ALB_Albumin": "ALB",
    "A_G_Ratio_Albumin_and_Globulin_Ratio": "A_G_Ratio",
}
patients_raw.rename(columns=canonical_map, inplace=True)

BUSINESS_MEANING = {
    "ID": "Unique patient record identifier; join key, excluded from modelling.",
    "Age": "Patient age in years.", "Gender": "Recorded gender category.",
    "TB": "Total bilirubin.", "DB": "Direct bilirubin.",
    "Alkphos": "Alkaline phosphatase enzyme level.",
    "Sgpt": "ALT/SGPT enzyme level.", "Sgot": "AST/SGOT enzyme level.",
    "TP": "Total protein.", "ALB": "Albumin.",
    "A_G_Ratio": "Albumin-to-globulin ratio.",
    "State_Code": "Encoded state; mapped for quality review.",
    "City_Code": "Encoded city; mapped for quality review.",
    "Status": "Target code: 1=Liver Patient, 2=Non-Liver Patient.",
    "City_name": "Decoded city name.", "State_Name": "Decoded state name.",
}
IMPORTANCE = {
    "ID": "Integration and traceability only", "Status": "Model outcome",
    "State_Code": "Mapping validation; excluded from baseline",
    "City_Code": "Mapping validation; excluded from baseline",
}
def dictionary_row(column, dtype):
    return {"Column_Name": column, "Data_Type": str(dtype),
            "Business_Meaning": BUSINESS_MEANING.get(column, "Source attribute; validate before use."),
            "Importance": IMPORTANCE.get(column, "Candidate explanatory feature")}

data_dictionary = pd.DataFrame(
    [dictionary_row(c, patients_raw[c].dtype) for c in patients_raw.columns] +
    [dictionary_row(c, status_raw[c].dtype) for c in status_raw.columns if c not in patients_raw]
).drop_duplicates("Column_Name")
print(data_dictionary.to_string(index=False))
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The dictionary distinguishes predictive measurements from identifiers, targets,
# and lookup fields, supporting leakage prevention and stakeholder review.

# =============================================================================
# %%
# CELL 6: DATA QUALITY ASSESSMENT
# =============================================================================
def quality_report(name, frame):
    return pd.DataFrame({
        "Dataset": name, "Column": frame.columns,
        "Data_Type": frame.dtypes.astype(str).values,
        "Missing_Count": frame.isna().sum().values,
        "Null_Percentage": (frame.isna().mean().values * 100).round(3),
        "Unique_Count": frame.nunique(dropna=True).values,
    })

quality_df = pd.concat([quality_report(n, f) for n, f in raw_tables.items()],
                       ignore_index=True)
duplicate_summary = pd.DataFrame([
    {"Dataset": n, "Rows": len(f), "Exact_Duplicates": int(f.duplicated().sum())}
    for n, f in raw_tables.items()
])
consistency_checks = {
    "patient_id_missing": int(patients_raw.get("ID", pd.Series(dtype=float)).isna().sum()),
    "patient_id_duplicates": int(patients_raw.get("ID", pd.Series(dtype=float)).duplicated().sum()),
    "status_id_duplicates": int(status_raw.get("ID", pd.Series(dtype=float)).duplicated().sum()),
    "invalid_age": int(((pd.to_numeric(patients_raw.get("Age"), errors="coerce") < 0) |
                        (pd.to_numeric(patients_raw.get("Age"), errors="coerce") > 120)).sum()),
}
for c in ["TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A_G_Ratio"]:
    if c in patients_raw:
        consistency_checks[f"negative_{c}"] = int((pd.to_numeric(patients_raw[c], errors="coerce") < 0).sum())
print("Quality report:\n", quality_df.to_string(index=False))
print("Duplicate summary:\n", duplicate_summary.to_string(index=False))
print("Consistency checks:\n", json.dumps(consistency_checks, indent=2))
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Missingness is quantified before imputation; duplicate keys and impossible
# values are reported separately because they represent different remediation risks.

# =============================================================================
# %%
# CELL 7: DATA INTEGRATION
# =============================================================================
def assert_required(frame, required, name):
    absent = sorted(set(required) - set(frame.columns))
    if absent:
        raise ValueError(f"{name} missing required columns: {absent}")

assert_required(patients_raw, ["ID", "City_Code", "State_Code"], "Patients")
assert_required(status_raw, ["ID", "Status"], "Status")
assert_required(city_raw, ["City_Code", "State_Code", "City_name"], "City lookup")
assert_required(state_raw, ["State_Code", "State_Name"], "State lookup")

# Key cleanup is limited to surrounding spaces and case for encoded keys.
for frame, cols in [(patients_raw, ["City_Code", "State_Code"]),
                    (city_raw, ["City_Code", "State_Code"]),
                    (state_raw, ["State_Code"])]:
    for col in cols:
        frame[col] = frame[col].astype("string").str.strip().str.upper()

status_orphans = status_raw.loc[~status_raw["ID"].isin(patients_raw["ID"])]
patient_status_unmatched = patients_raw.loc[~patients_raw["ID"].isin(status_raw["ID"])]

integrated = patients_raw.merge(status_raw[["ID", "Status"]], on="ID", how="left",
                                validate="one_to_one", indicator="_status_merge")
integrated = integrated.merge(
    city_raw.rename(columns={"State_Code": "City_Lookup_State_Code"}),
    on="City_Code", how="left", validate="many_to_one", indicator="_city_merge")
integrated = integrated.merge(state_raw, on="State_Code", how="left",
                              validate="many_to_one", indicator="_state_merge")
integrated["City_State_Consistent"] = (
    integrated["State_Code"] == integrated["City_Lookup_State_Code"])
join_report = pd.DataFrame([
    {"Join": "Patient-to-Status", "Matched": int((integrated["_status_merge"] == "both").sum()),
     "Total": len(integrated), "Match_Rate_Pct": round((integrated["_status_merge"] == "both").mean()*100, 3),
     "Unmatched": int((integrated["_status_merge"] != "both").sum())},
    {"Join": "Patient-to-City", "Matched": int((integrated["_city_merge"] == "both").sum()),
     "Total": len(integrated), "Match_Rate_Pct": round((integrated["_city_merge"] == "both").mean()*100, 3),
     "Unmatched": int((integrated["_city_merge"] != "both").sum())},
    {"Join": "Patient-to-State", "Matched": int((integrated["_state_merge"] == "both").sum()),
     "Total": len(integrated), "Match_Rate_Pct": round((integrated["_state_merge"] == "both").mean()*100, 3),
     "Unmatched": int((integrated["_state_merge"] != "both").sum())},
])
print(join_report.to_string(index=False))
print("Status orphan rows:", len(status_orphans),
      "Patient IDs without Status:", len(patient_status_unmatched),
      "City/state inconsistencies:", int((~integrated["City_State_Consistent"].fillna(False)).sum()))
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Merge validation enforces intended cardinality. Match rates and orphan records
# are retained as auditable evidence rather than silently discarded.

# =============================================================================
# %%
# CELL 8: DATA CLEANING
# =============================================================================
before = {"Rows": len(integrated), "Columns": len(integrated.columns),
          "Missing_Cells": int(integrated.isna().sum().sum()),
          "Exact_Duplicates": int(integrated.duplicated().sum())}
cleaned = integrated.copy()
cleaned["Gender"] = (cleaned["Gender"].astype("string").str.strip().str.title()
                     .replace({"M": "Male", "F": "Female"}))
for col in ["Age", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A_G_Ratio"]:
    cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
cleaned.loc[~cleaned["Age"].between(0, 120), "Age"] = np.nan
for col in ["TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A_G_Ratio"]:
    cleaned.loc[cleaned[col] < 0, col] = np.nan
cleaned["Status_Label"] = cleaned["Status"].map({1: "Liver Patient", 2: "Non-Liver Patient"})
cleaned["Target"] = cleaned["Status"].map({1: 1, 2: 0})
invalid_status_rows = cleaned[cleaned["Target"].isna()].copy()
cleaned = cleaned.loc[cleaned["Target"].notna()].drop_duplicates().copy()
cleaned["Target"] = cleaned["Target"].astype(int)
after = {"Rows": len(cleaned), "Columns": len(cleaned.columns),
         "Missing_Cells": int(cleaned.isna().sum().sum()),
         "Exact_Duplicates": int(cleaned.duplicated().sum())}
before_after = pd.DataFrame([before, after], index=["Before", "After"])
print(before_after)
print("Assumptions: target must be valid; feature missingness is imputed inside the model pipeline; "
      "clinically plausible high positive values are not automatically deleted.")
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Cleaning standardizes representation and converts impossible values to missing.
# Predictive imputation remains inside the pipeline to prevent test-set leakage.

# =============================================================================
# %%
# CELL 9: EDA OVERVIEW
# =============================================================================
clinical_cols = ["Age", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A_G_Ratio"]
overview = pd.DataFrame({"Metric": ["Rows", "Columns", "Positive records", "Negative records", "Positive rate %"],
                         "Value": [len(cleaned), len(cleaned.columns), int(cleaned.Target.sum()),
                                   int((cleaned.Target == 0).sum()), round(cleaned.Target.mean()*100, 2)]})
feature_summary = cleaned[clinical_cols].describe().T
feature_summary["skewness"] = cleaned[clinical_cols].skew(numeric_only=True)
print(overview.to_string(index=False)); print(feature_summary)
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The overview establishes analytic sample size, class balance, and the magnitude
# and skew of clinical features before modelling choices are made.

# =============================================================================
# %%
# CELL 10: TARGET VARIABLE ANALYSIS
# =============================================================================
target_distribution = (cleaned["Status_Label"].value_counts(dropna=False)
                       .rename_axis("Status").reset_index(name="Count"))
target_distribution["Percentage"] = (target_distribution["Count"] / len(cleaned) * 100).round(2)
print(target_distribution.to_string(index=False))
plt.figure(figsize=(8, 5)); ax = sns.countplot(data=cleaned, x="Status_Label", order=target_distribution.Status, color="#4C78A8")
for p in ax.patches: ax.annotate(f"{int(p.get_height()):,}", (p.get_x()+p.get_width()/2, p.get_height()), ha="center", va="bottom")
plt.title("Liver Disease Status Distribution"); plt.xlabel("Verified status code mapping"); plt.ylabel("Records")
plt.tight_layout(); plt.savefig(FIGURE_DIR / "01_target_distribution.png", dpi=160); plt.close()
print("Implication: accuracy must be interpreted with recall, specificity, F1, ROC-AUC and PR-AUC. "
      "Recommendation: preserve class proportions using stratification and review false negatives.")
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Class balance determines whether accuracy is informative and supports selecting
# threshold-sensitive metrics appropriate for a healthcare decision-support baseline.

# =============================================================================
# %%
# CELL 11: DEMOGRAPHIC ANALYSIS
# =============================================================================
demographic_summary = cleaned.groupby("Status_Label").agg(
    Records=("ID", "count"), Age_Mean=("Age", "mean"), Age_Median=("Age", "median"),
    Age_SD=("Age", "std")).round(2)
gender_crosstab = pd.crosstab(cleaned["Gender"], cleaned["Status_Label"], normalize="index").mul(100).round(2)
print(demographic_summary); print(gender_crosstab)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.histplot(data=cleaned, x="Age", hue="Status_Label", kde=True, element="step", ax=axes[0])
sns.kdeplot(data=cleaned, x="Age", hue="Status_Label", common_norm=False, ax=axes[1])
sns.countplot(data=cleaned, x="Gender", hue="Status_Label", ax=axes[2])
axes[0].set_title("Age distribution by status"); axes[1].set_title("Age density by status"); axes[2].set_title("Gender and status counts")
plt.tight_layout(); plt.savefig(FIGURE_DIR / "02_demographics.png", dpi=160); plt.close()
print("Interpretation: demographic differences are associations in this sample, not causal effects. "
      "Subgroup performance should be reviewed before any operational use.")
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Demographic patterns provide context and fairness checkpoints; they do not prove
# that age or gender causes liver disease.

# =============================================================================
# %%
# CELL 12: CLINICAL FEATURE ANALYSIS
# =============================================================================
clinical_interpretations = {
    "TB": "Total bilirubin reflects bilirubin burden.", "DB": "Direct bilirubin is the conjugated component.",
    "Alkphos": "Alkaline phosphatase may reflect hepatobiliary patterns but is not liver-specific.",
    "Sgpt": "ALT is an enzyme associated with hepatocellular injury patterns.",
    "Sgot": "AST is less liver-specific and should be interpreted with context.",
    "ALB": "Albumin relates to protein synthesis and broader nutritional/systemic context.",
    "TP": "Total protein combines albumin and globulin components.",
    "A_G_Ratio": "Albumin/globulin balance may add information beyond component values.",
}
for feature in ["TB", "DB", "Alkphos", "Sgpt", "Sgot", "ALB", "TP", "A_G_Ratio"]:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(data=cleaned, x=feature, hue="Status_Label", kde=True, ax=axes[0])
    sns.boxplot(data=cleaned, x="Status_Label", y=feature, ax=axes[1], color="#72B7B2")
    sns.violinplot(data=cleaned, x="Status_Label", y=feature, cut=0, ax=axes[2], color="#F2CF5B")
    for ax in axes: ax.tick_params(axis="x", rotation=15)
    plt.suptitle(f"{feature}: distribution and status comparison")
    plt.tight_layout(); plt.savefig(FIGURE_DIR / f"clinical_{feature}.png", dpi=150); plt.close()
    grouped = cleaned.groupby("Status_Label")[feature].agg(["count", "median", "mean", "std"]).round(3)
    print(f"\n{feature}: {clinical_interpretations[feature]}\n{grouped}\n"
          "Interpretation: separation may support prediction, while overlap means the measure cannot diagnose on its own.")
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Clinical distributions are examined by target with robust and conventional
# summaries. Extreme laboratory values are flagged, not automatically removed.

# =============================================================================
# %%
# CELL 13: STATISTICAL ANALYSIS
# =============================================================================
descriptive_statistics = cleaned[clinical_cols].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
descriptive_statistics["skewness"] = cleaned[clinical_cols].skew()
correlation_matrix = cleaned[clinical_cols + ["Target"]].corr(method="spearman")
print(descriptive_statistics); print(correlation_matrix)
plt.figure(figsize=(11, 8)); sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Spearman Correlation Matrix"); plt.tight_layout(); plt.savefig(FIGURE_DIR / "03_correlation_heatmap.png", dpi=160); plt.close()
pair_cols = ["Age", "TB", "DB", "Sgpt", "Sgot", "ALB", "Target"]
pair_sample = cleaned[pair_cols].dropna().sample(min(2500, cleaned[pair_cols].dropna().shape[0]), random_state=RANDOM_STATE)
pair_sample["Status"] = pair_sample["Target"].map({1: "Liver Patient", 0: "Non-Liver Patient"})
g = sns.pairplot(pair_sample.drop(columns="Target"), hue="Status", corner=True, plot_kws={"alpha": .35, "s": 14})
g.figure.suptitle("Selected Pairwise Relationships (sampled for readability)", y=1.02)
g.savefig(FIGURE_DIR / "04_pairplot.png", dpi=130); plt.close("all")
print("Interpretation: strong correlations between related laboratory measures may create coefficient instability. "
      "Logistic Regression remains useful as a transparent baseline, but coefficients are not causal effects.")
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Descriptive and rank-correlation analysis identifies skew, redundancy, and
# relationships. Pair plots are sampled only for rendering, not model training.

# =============================================================================
# %%
# CELL 14: OUTLIER ANALYSIS
# =============================================================================
outlier_rows = []
for col in clinical_cols:
    series = cleaned[col].dropna(); q1, q3 = series.quantile([.25, .75]); iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    count = int(((series < lower) | (series > upper)).sum())
    outlier_rows.append({"Feature": col, "Q1": q1, "Q3": q3, "IQR": iqr,
                         "Lower_Bound": lower, "Upper_Bound": upper,
                         "Outlier_Count": count, "Outlier_Percentage": round(count/len(series)*100, 2)})
outlier_report = pd.DataFrame(outlier_rows)
print(outlier_report.to_string(index=False))
plt.figure(figsize=(12, 6)); sns.boxplot(data=cleaned[clinical_cols], orient="h", color="#72B7B2")
plt.title("IQR Outlier Review Across Clinical Features"); plt.tight_layout(); plt.savefig(FIGURE_DIR / "05_outliers.png", dpi=160); plt.close()
print("Decision: retain plausible positive extreme values because they may carry real clinical signal. "
      "Use median imputation and scaling, monitor influence, and investigate source records rather than blanket deletion.")
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# IQR flags are statistical outliers, not proof of error. Retention protects rare
# clinical patterns while explicit invalid-value rules address impossible values.

# =============================================================================
# %%
# CELL 15: FEATURE ENGINEERING
# =============================================================================
model_data = cleaned.copy()
model_data["Age_Group"] = pd.cut(model_data["Age"], bins=[0, 18, 35, 50, 65, 120],
                                 labels=["0-18", "19-35", "36-50", "51-65", "66+"], include_lowest=True)
model_data["DB_TB_Ratio"] = np.where(model_data["TB"] > 0, model_data["DB"] / model_data["TB"], np.nan)
model_data["AST_ALT_Ratio"] = np.where(model_data["Sgpt"] > 0, model_data["Sgot"] / model_data["Sgpt"], np.nan)
model_data["Estimated_Globulin"] = model_data["TP"] - model_data["ALB"]
model_data["Enzyme_Burden_Log"] = np.log1p(model_data[["Alkphos", "Sgpt", "Sgot"]].clip(lower=0).sum(axis=1, min_count=1))
feature_engineering_log = pd.DataFrame([
    ["Age_Group", "Age bins: 0-18, 19-35, 36-50, 51-65, 66+", "Captures non-linear life-stage patterns", "Interpretable categorization"],
    ["DB_TB_Ratio", "DB / TB when TB > 0", "Relative conjugated bilirubin contribution", "Scale-independent bilirubin pattern"],
    ["AST_ALT_Ratio", "Sgot / Sgpt when Sgpt > 0", "Relative AST-to-ALT pattern", "May capture information beyond absolute enzymes"],
    ["Estimated_Globulin", "TP - ALB", "Approximate globulin component", "Complements albumin and total protein"],
    ["Enzyme_Burden_Log", "log(1 + Alkphos + Sgpt + Sgot)", "Robust summary of enzyme magnitude", "Reduces right-skew while preserving order"],
], columns=["Feature", "Formula", "Business_Rationale", "Potential_Benefit"])
print(feature_engineering_log.to_string(index=False))
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Features are transparent, reproducible and clinically motivated. Ratios use safe
# denominators, and redundancy is acknowledged for coefficient interpretation.

# =============================================================================
# %%
# CELL 16: FEATURE SELECTION
# =============================================================================
selected_features = ["Age", "Gender", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A_G_Ratio",
                     "Age_Group", "DB_TB_Ratio", "AST_ALT_Ratio", "Estimated_Globulin", "Enzyme_Burden_Log"]
# Convert pandas extension missing values to standard np.nan for sklearn compatibility.
for _categorical in ["Gender", "Age_Group"]:
    model_data[_categorical] = model_data[_categorical].astype(object)
    model_data[_categorical] = model_data[_categorical].where(pd.notna(model_data[_categorical]), np.nan)
excluded_features = {
    "ID": "Direct identifier; no clinical predictive meaning and leakage/memorization risk.",
    "Status/Status_Label/Target": "Outcome and derived outcome fields; including them would be direct leakage.",
    "City/State codes and names": "Excluded from baseline because geography may proxy access, socioeconomic status or collection site and impair portability.",
    "Merge indicators": "Data-engineering audit fields, not patient characteristics.",
}
feature_selection_log = pd.DataFrame(
    [{"Field": f, "Decision": "Include", "Rationale": "Demographic or liver-function feature available before prediction."} for f in selected_features] +
    [{"Field": f, "Decision": "Exclude", "Rationale": r} for f, r in excluded_features.items()])
print(feature_selection_log.to_string(index=False))
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Selection prioritizes pre-outcome, interpretable variables and explicitly excludes
# identifiers, target-derived fields, pipeline artifacts, and potentially sensitive proxies.

# =============================================================================
# %%
# CELL 17: TRAIN TEST SPLIT
# =============================================================================
X = model_data[selected_features].copy(); y = model_data["Target"].copy()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
print("Train:", X_train.shape, y_train.value_counts(normalize=True).round(4).to_dict())
print("Test:", X_test.shape, y_test.value_counts(normalize=True).round(4).to_dict())
# Stratification preserves outcome prevalence, enabling fairer train/test comparison.
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The fixed 80:20 stratified split is reproducible and keeps the test set untouched
# until final evaluation.

# =============================================================================
# %%
# CELL 18: PREPROCESSING PIPELINE
# =============================================================================
numeric_features = [c for c in selected_features if c not in ["Gender", "Age_Group"]]
categorical_features = ["Gender", "Age_Group"]
numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
try:
    one_hot = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
except TypeError:
    one_hot = OneHotEncoder(handle_unknown="ignore", drop="first", sparse=False)
categorical_pipeline = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", one_hot)])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
], remainder="drop", verbose_feature_names_out=True)
print("Numeric:", numeric_features); print("Categorical:", categorical_features)
# Median is robust to skew/outliers; scaling supports stable regularized coefficients.
# Mode and one-hot encoding handle categorical inputs without imposing false order.
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# All learned preprocessing is fitted only on training data through a Pipeline,
# preventing information from the held-out test set influencing transformations.

# =============================================================================
# %%
# CELL 19: LOGISTIC REGRESSION THEORY
# =============================================================================
LOGISTIC_THEORY = """
Logistic Regression estimates the log-odds of the positive class as a weighted
linear combination of features and converts this value to a 0-1 probability.
It is selected as the baseline because it is fast, reproducible, regularized,
and comparatively interpretable through coefficients and odds ratios.
Advantages include transparency and stable deployment. Limitations include a
linear log-odds assumption, sensitivity to multicollinearity, threshold dependence,
and inability to establish causality or diagnosis.
"""
print(LOGISTIC_THEORY)
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Logistic Regression provides an interpretable benchmark against which future
# nonlinear methods can be compared under the same split and metrics.

# =============================================================================
# %%
# CELL 20: MODEL TRAINING
# =============================================================================
model = Pipeline([("preprocessor", preprocessor),
                  ("classifier", LogisticRegression(max_iter=2000, solver="liblinear",
                                                    class_weight="balanced", random_state=RANDOM_STATE))])
model.fit(X_train, y_train)
print("Training completed successfully.")
print(model.named_steps["classifier"].get_params())
# class_weight='balanced' is learned from training labels only and is used because
# missed positive cases deserve attention; it does not replace threshold review.
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Training combines preprocessing and estimation into one leakage-safe object with
# explicit, reproducible parameters.

# =============================================================================
# %%
# CELL 21: MODEL EVALUATION
# =============================================================================
y_pred = model.predict(X_test); y_prob = model.predict_proba(X_test)[:, 1]
tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
specificity = tn / (tn + fp) if (tn + fp) else np.nan
metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall_Sensitivity": recall_score(y_test, y_pred, zero_division=0),
    "Specificity": specificity, "F1_Score": f1_score(y_test, y_pred, zero_division=0),
    "ROC_AUC": roc_auc_score(y_test, y_prob),
    "PR_AUC": average_precision_score(y_test, y_prob),
}
metrics_df = pd.DataFrame({"Metric": metrics.keys(), "Value": metrics.values()})
metrics_df["Value"] = metrics_df["Value"].round(4)
print(metrics_df.to_string(index=False)); print(classification_report(y_test, y_pred, target_names=["Non-Liver", "Liver"], zero_division=0))
print("Interpretation: recall measures captured positive records; specificity measures correctly excluded negatives; "
      "precision measures reliability of positive flags; ROC-AUC/PR-AUC assess ranking across thresholds.")
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# No single metric is treated as sufficient. Error balance is interpreted in the
# context of a screening-support baseline, not a diagnostic claim.

# =============================================================================
# %%
# CELL 22: CONFUSION MATRIX
# =============================================================================
cm = np.array([[tn, fp], [fn, tp]])
plt.figure(figsize=(6, 5)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Predicted Non-Liver", "Predicted Liver"],
    yticklabels=["Actual Non-Liver", "Actual Liver"])
plt.title("Confusion Matrix at Threshold 0.50"); plt.tight_layout(); plt.savefig(FIGURE_DIR / "06_confusion_matrix.png", dpi=170); plt.close()
print(f"TN={tn}: correctly excluded; FP={fp}: positive flag for a negative record; "
      f"FN={fn}: missed positive record; TP={tp}: correctly flagged positive.")
print("Healthcare implication: false negatives warrant explicit monitoring and threshold review, but changing the threshold also changes false positives and workload.")
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The confusion matrix translates aggregate metrics into operational error counts
# at the explicit default threshold of 0.50.

# =============================================================================
# %%
# CELL 23: ROC CURVE
# =============================================================================
fpr, tpr, roc_thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(7, 6)); plt.plot(fpr, tpr, label=f"Logistic Regression (AUC={metrics['ROC_AUC']:.3f})")
plt.plot([0, 1], [0, 1], "--", color="grey", label="No-skill reference")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curve"); plt.legend(); plt.tight_layout()
plt.savefig(FIGURE_DIR / "07_roc_curve.png", dpi=170); plt.close()
print(f"ROC-AUC={metrics['ROC_AUC']:.4f}. It summarizes ranking discrimination across thresholds; it does not establish calibration or clinical utility.")
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# ROC analysis shows threshold-independent discrimination while preserving the
# need for operational threshold and calibration review.

# =============================================================================
# %%
# CELL 24: PRECISION RECALL CURVE
# =============================================================================
pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_test, y_prob)
plt.figure(figsize=(7, 6)); plt.plot(pr_recall, pr_precision, label=f"PR-AUC={metrics['PR_AUC']:.3f}")
plt.axhline(y_test.mean(), linestyle="--", color="grey", label=f"Positive prevalence={y_test.mean():.3f}")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve"); plt.legend(); plt.tight_layout()
plt.savefig(FIGURE_DIR / "08_precision_recall_curve.png", dpi=170); plt.close()
print("Higher recall generally requires accepting more false positives and lower precision. "
      "Thresholds must be aligned with review capacity and validated with clinical governance.")
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The PR curve makes positive-class trade-offs visible, particularly when class
# frequencies are unequal.

# =============================================================================
# %%
# CELL 25: FEATURE IMPORTANCE
# =============================================================================
feature_names = model.named_steps["preprocessor"].get_feature_names_out()
coefficients = model.named_steps["classifier"].coef_[0]
feature_importance = pd.DataFrame({"Feature": feature_names, "Coefficient": coefficients})
feature_importance["Odds_Ratio"] = np.exp(feature_importance["Coefficient"])
feature_importance["Absolute_Coefficient"] = feature_importance["Coefficient"].abs()
feature_importance = feature_importance.sort_values("Absolute_Coefficient", ascending=False).reset_index(drop=True)
print(feature_importance.head(20).to_string(index=False))
plot_imp = feature_importance.head(15).sort_values("Coefficient")
plt.figure(figsize=(10, 7)); sns.barplot(data=plot_imp, x="Coefficient", y="Feature", hue="Coefficient", palette="coolwarm", legend=False)
plt.axvline(0, color="black", linewidth=1); plt.title("Top Logistic Regression Drivers by Standardized Coefficient")
plt.tight_layout(); plt.savefig(FIGURE_DIR / "09_feature_importance.png", dpi=170); plt.close()
print("Positive coefficients increase estimated positive-class odds conditional on other model inputs; negative coefficients decrease them. "
      "Correlation and engineered redundancy mean coefficients are not causal or standalone clinical thresholds.")
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Coefficients and odds ratios support transparency, but interpretation is
# conditional, model-specific, and affected by collinearity.

# =============================================================================
# %%
# CELL 26: KEY FINDINGS
# =============================================================================
def pct(x): return f"{x*100:.1f}%"
top_corr = correlation_matrix["Target"].drop("Target").abs().sort_values(ascending=False).index[0]
top_driver = feature_importance.iloc[0]["Feature"]
findings = [
    ["Outcome prevalence", f"{int(y.sum()):,} of {len(y):,} records ({pct(y.mean())}) are coded as liver patients.", "Accuracy alone can mislead.", "Use sensitivity, specificity, F1, ROC-AUC and PR-AUC."],
    ["Integration", f"Patient-to-status match rate is {join_report.loc[0, 'Match_Rate_Pct']:.2f}%.", "Unmatched outcomes cannot support supervised learning.", "Resolve unmatched IDs before production use."],
    ["Geographic mapping", f"City and state match rates are {join_report.loc[1, 'Match_Rate_Pct']:.2f}% and {join_report.loc[2, 'Match_Rate_Pct']:.2f}%.", "Mapping gaps reduce geographic interpretability.", "Maintain governed reference tables and reject ambiguous codes."],
    ["Missingness", f"The largest patient-field null rate is {quality_df[quality_df.Dataset=='Patients'].Null_Percentage.max():.2f}%.", "Complete-case deletion could reduce power or introduce bias.", "Use train-fitted median/mode imputation and monitor missingness drift."],
    ["Outliers", f"The highest IQR outlier rate is {outlier_report.Outlier_Percentage.max():.2f}% for {outlier_report.sort_values('Outlier_Percentage').iloc[-1].Feature}.", "Rare values may be signal or data errors.", "Retain plausible values; validate units and source records."],
    ["Skew", f"The most skewed clinical feature is {feature_summary.skewness.abs().idxmax()} (skew={feature_summary.loc[feature_summary.skewness.abs().idxmax(), 'skewness']:.2f}).", "Linear models may be influenced by long tails.", "Compare robust transforms and nonlinear models in later milestones."],
    ["Correlation", f"{top_corr} has the strongest absolute Spearman association with Target among reviewed numeric fields.", "Association may support ranking but is not causation.", "Interpret jointly and validate externally."],
    ["Sensitivity", f"Baseline sensitivity is {metrics['Recall_Sensitivity']:.3f}.", "False negatives remain possible.", "Review thresholds and FN profiles with clinical governance."],
    ["Specificity", f"Baseline specificity is {metrics['Specificity']:.3f}.", "Lower specificity increases review workload.", "Quantify capacity before threshold changes."],
    ["Discrimination", f"ROC-AUC={metrics['ROC_AUC']:.3f}; PR-AUC={metrics['PR_AUC']:.3f}.", "The model provides a baseline ranking benchmark, not diagnosis.", "Compare against tuned ML/DL under the same held-out split."],
    ["Primary model driver", f"The largest absolute standardized coefficient is {top_driver}.", "Driver magnitude is model- and correlation-dependent.", "Use coefficient review with domain experts; avoid causal language."],
    ["Geography decision", "Geographic fields were excluded from the predictive baseline.", "Reduces proxy-bias and portability risk.", "Evaluate geography only in a governed sensitivity/fairness analysis."],
]
findings_df = pd.DataFrame(findings, columns=["Finding", "Observation", "Business_Impact", "Recommendation"])
print(findings_df.to_string(index=False))
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Findings connect measured evidence to business impact and a concrete action,
# avoiding unsupported diagnosis or causal inference.

# =============================================================================
# %%
# CELL 27: RESPONSIBLE AI
# =============================================================================
responsible_ai = pd.DataFrame([
    ["Fairness", "Error rates may differ by gender, age group or location.", "Report subgroup sensitivity/specificity with sample sizes; do not infer fairness from aggregate metrics."],
    ["Bias", "Historical sampling and status labels may encode care-access or measurement bias.", "Document provenance, label definition and representativeness; perform external validation."],
    ["Privacy", "ID and geography can increase re-identification risk.", "Exclude ID from modelling, minimize exports, enforce role-based access and retention controls."],
    ["Transparency", "A probability can be mistaken for diagnosis.", "Display model version, threshold, input limitations and explicit non-diagnostic language."],
    ["Explainability", "Coefficients may change with correlated inputs.", "Present conditional coefficients/odds ratios and caveats; add SHAP only after validation."],
    ["Healthcare risk", "False negatives may delay review; false positives may create anxiety/workload.", "Use human oversight, escalation pathways, prospective monitoring and threshold governance."],
], columns=["Principle", "Healthcare_Specific_Risk", "Control"])
print(responsible_ai.to_string(index=False))
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Responsible use requires fairness testing, privacy controls, transparent limits,
# human oversight, and continuous monitoring beyond technical performance.

# =============================================================================
# %%
# CELL 28: BUSINESS RECOMMENDATIONS
# =============================================================================
recommendations = {
    "Short term (0-3 months)": ["Resolve unmatched/ambiguous keys and confirm laboratory units.", "Review false negatives and threshold 0.50 with qualified clinical stakeholders.", "Publish a data dictionary, decision log and non-diagnostic disclaimer."],
    "Medium term (3-6 months)": ["Compare Random Forest and gradient boosting using cross-validation and the same test split.", "Evaluate calibration and subgroup sensitivity/specificity with confidence intervals.", "Implement versioned data-quality rules and drift monitoring."],
    "Long term (6-12+ months)": ["Conduct temporal and external-site validation before operational use.", "Establish MLOps monitoring, access controls, model cards and incident escalation.", "Prospectively evaluate workflow benefit, workload and unintended harms."],
}
print(json.dumps(recommendations, indent=2))
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Recommendations sequence foundational data controls before model expansion and
# require validation and governance before any real-world decision support.

# =============================================================================
# %%
# CELL 29: LIMITATIONS
# =============================================================================
limitations = [
    "Observational supplied data cannot establish causal relationships.",
    "Status coding is assumed authoritative after mapping 1=positive and 2=negative; label-generation details are not supplied.",
    "Clinical units, reference ranges, comorbidities, medications and longitudinal context are unavailable.",
    "Single holdout performance may vary; external and temporal validation are absent.",
    "Logistic Regression assumes additive linear effects on log-odds unless features encode nonlinearity.",
    "IQR outliers may be clinically valid; source-system verification is required.",
    "Gender categories reflect supplied data and may not represent the population fully.",
    "Geography was excluded to reduce proxy risk, so location-specific generalization is not assessed.",
]
print("\n".join(f"- {x}" for x in limitations))
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Limitations constrain what can be claimed and define the evidence required before
# extending the prototype beyond education and analytical review.

# =============================================================================
# %%
# CELL 30: FUTURE IMPROVEMENTS
# =============================================================================
future = pd.DataFrame([
    ["Random Forest", "Capture nonlinearities/interactions", "Tune depth, leaves, class weights; use permutation importance."],
    ["XGBoost/HistGradientBoosting", "Strong tabular-data benchmark", "Tune learning rate, depth and estimators using training-fold CV only."],
    ["Hyperparameter tuning", "Reduce arbitrary configuration", "Use StratifiedKFold and a predeclared primary metric such as recall or PR-AUC."],
    ["Explainable AI", "Improve case-level review", "Use SHAP/permutation importance with correlation and causality caveats."],
    ["Calibration", "Assess probability reliability", "Add calibration curves, Brier score and calibration-in-the-large."],
    ["MLOps", "Govern reproducibility and drift", "Version data/model, monitor missingness, prevalence, subgroup errors and rollback triggers."],
], columns=["Improvement", "Purpose", "Implementation_Guardrail"])
print(future.to_string(index=False))
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Future models should improve discrimination only under leakage-safe validation,
# while calibration, fairness, explainability and operations remain first-class criteria.

# =============================================================================
# %%
# CELL 31: FINAL CONCLUSION
# =============================================================================
FINAL_CONCLUSION = f"""
Milestone 1 created a governed analytical dataset from the patient, target and
geographic lookup sources; quantified quality and mapping outcomes; explored
demographic and liver-function patterns; engineered transparent features; and
trained a leakage-safe Logistic Regression baseline with a fixed stratified split.

At threshold 0.50, the model achieved accuracy {metrics['Accuracy']:.3f},
sensitivity {metrics['Recall_Sensitivity']:.3f}, specificity {metrics['Specificity']:.3f},
F1 {metrics['F1_Score']:.3f}, ROC-AUC {metrics['ROC_AUC']:.3f}, and PR-AUC
{metrics['PR_AUC']:.3f}. These values describe this held-out sample only.

Recommendation: use the result as the comparison baseline for later milestones,
resolve remaining data-quality issues, validate units and labels, examine subgroup
errors and thresholds, and complete calibration/external validation before any
operational consideration. This is analytical decision support, not diagnosis.
"""
print(FINAL_CONCLUSION)
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The milestone meets the baseline analytical objective while preserving clear
# boundaries around evidence, generalizability and clinical use.

# =============================================================================
# %%
# CELL 32: EXPORTS
# =============================================================================
# Export only audit-ready outputs. Direct identifiers are retained only in the
# controlled cleaned dataset and test prediction audit; protect these files.
cleaned_export_cols = [c for c in model_data.columns if not c.startswith("_")]
model_data[cleaned_export_cols].to_csv(OUTPUT_DIR / "cleaned_integrated_data.csv", index=False)
metrics_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
predictions = pd.DataFrame({"ID": model_data.loc[X_test.index, "ID"], "Actual_Target": y_test,
                            "Predicted_Target": y_pred, "Predicted_Probability": y_prob})
predictions["Threshold"] = 0.50
predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
feature_importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
findings_df.to_csv(OUTPUT_DIR / "findings_summary.csv", index=False)
quality_df.to_csv(OUTPUT_DIR / "data_quality_report.csv", index=False)
join_report.to_csv(OUTPUT_DIR / "join_validation_report.csv", index=False)
outlier_report.to_csv(OUTPUT_DIR / "outlier_report.csv", index=False)
data_dictionary.to_csv(OUTPUT_DIR / "data_dictionary.csv", index=False)
feature_selection_log.to_csv(OUTPUT_DIR / "feature_selection_log.csv", index=False)
with open(OUTPUT_DIR / "run_manifest.json", "w", encoding="utf-8") as file:
    json.dump({"project": PROJECT_NAME, "candidate": CANDIDATE_NAME, "milestone": MILESTONE,
               "random_state": RANDOM_STATE, "train_rows": len(X_train), "test_rows": len(X_test),
               "positive_class": "1 = Liver Patient", "threshold": 0.50,
               "metrics": {k: float(v) for k, v in metrics.items()}}, file, indent=2)
print("Exports completed:")
for path in sorted(OUTPUT_DIR.rglob("*")):
    if path.is_file(): print(" -", path.relative_to(BASE_DIR))
# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The output package contains cleaned data, metrics, predictions, feature drivers,
# findings, data-quality evidence, figures and a reproducibility manifest.