# -*- coding: utf-8 -*-
# =============================================================================
# CELL 1: PROJECT TITLE PAGE
# =============================================================================
"""
###############################################################################
#                                                                             #
#   LIVER DISEASE PREDICTION & AI-POWERED DECISION SUPPORT                    #
#   Milestone 1 - EDA, Data Quality, Preprocessing & Baseline Model           #
#                                                                             #
###############################################################################

Project Name    : Liver Disease Prediction and AI-Powered Decision Support
Candidate Name  : Krishna Nagarajan
Milestone       : Milestone 1 - EDA + Model Building (100 marks)
Domain          : Healthcare Analytics / Clinical Decision Support
Deliverable     : Cell-wise Python notebook (.py, Jupyter "percent" compatible)
Suggested name  : Krishna_Nagarajan_LiverDisease_M1

OBJECTIVE
---------
Build a reproducible, quality-checked analytical dataset from the four
supplied files, explain the key patterns in patient demographics and liver
function tests (LFTs), and establish a transparent, leakage-safe baseline
Logistic Regression classifier that later milestones (ML, DL, GenAI) must beat.

DELIVERABLES (mapped to the milestone rubric)
---------------------------------------------
| Rubric task | What this file delivers                         | Cells   |
|-------------|-------------------------------------------------|---------|
| T1.1 - T1.4 | Load, validate, key checks, target mapping      | 4 - 8   |
| T2.1 - T2.5 | Descriptive stats, target, demographics, LFTs,  | 9 - 13  |
|             | correlations                                    |         |
| T3.1 - T3.4 | Lookup decoding, missing values, outliers,      | 7, 8,   |
|             | encoding and scaling                            | 14, 18  |
| T4.1 - T4.5 | Feature exclusion, engineering, split, pipeline,| 15 - 25 |
|             | baseline LR, full metric set                    |         |
| T5.1 - T5.4 | Findings, data-quality/decision log, model      | 26 - 32 |
|             | explanation, reproducible exports               |         |

HOW TO RUN
----------
1. Place the four data files in the same folder as this script, or set the
   environment variable LIVER_DATA_DIR to their folder. File names may use
   spaces or underscores (e.g. "Liver Patient Dataset.csv").
2. `python Krishna_Nagarajan_LiverDisease_M1.py`  (or open it in VS Code /
   Jupyter: every "# CELL" banner is a "# %%" cell boundary).
3. All tables, figures and logs are written to ./outputs/.

IMPORTANT DISCLAIMER
--------------------
All predictions and risk estimates in this project are educational and
analytical outputs only. They are NOT a diagnosis, NOT a treatment
recommendation, and NOT a substitute for professional medical judgement.
"""

# =============================================================================
# CELL 2: EXECUTIVE SUMMARY
# =============================================================================
"""
EXECUTIVE SUMMARY
=================

1. Business problem
-------------------
Liver disease often progresses silently. By the time symptoms such as
jaundice appear, damage may be advanced. Routine blood tests (bilirubin,
liver enzymes, proteins) are cheap and widely available, but the signal is
spread across many values that clinicians must read together. A hospital
network wants to know whether these routine values, plus basic
demographics, can support an analytical tool that flags records which look
like those of known liver patients - so that human reviewers can prioritise
follow-up.

2. Why liver disease prediction matters
---------------------------------------
* Early identification gives more room for lifestyle and clinical
  intervention before complications develop.
* LFT panels are ordered at very high volume; a triage aid could help
  reviewers focus attention where abnormal patterns cluster.
* A missed case (false negative) carries a different and usually higher
  cost than an unnecessary follow-up (false positive). Every modelling
  choice in this file is read through that lens.

3. Dataset overview
-------------------
* Liver Patient Dataset.csv - 30,677 patient rows x 13 columns: ID, age,
  gender, 8 laboratory measurements, City_Code, State_Code. No target.
* Status.xlsx - 30,677 rows: ID + Status (1 = Liver Patient,
  2 = Non-Liver Patient).
* Cityname_statecode.xlsx - 29-row city lookup (City Code -> State Code,
  City name).
* Statecode_name.xlsx - 36-row state lookup (State Code -> State Name).

4. Project scope (Milestone 1)
------------------------------
In scope : data validation, integration, cleaning, EDA, feature engineering,
           leakage-safe preprocessing, baseline Logistic Regression,
           evaluation, responsible-AI review, documentation and exports.
Out of scope (later milestones): tree ensembles and tuning (M2), neural
           networks and NLP (M3), GenAI / RAG / Text-to-SQL assistant (M4).

5. Expected outcomes
--------------------
* A cleaned, joined, documented analytical dataset with a decision log.
* Evidence-based EDA observations, without causal claims.
* A baseline model with an honest, full metric set (not accuracy alone),
  an explicit positive-class definition, and a clear statement of what the
  numbers do and do not mean.

Headline results are printed dynamically in CELL 31 so that the narrative
always matches the executed outputs.
"""

# =============================================================================
# CELL 3: IMPORT LIBRARIES
# =============================================================================
# Every library below has a specific job. Nothing is imported "just in case".
#
# | Library                     | Why it is used                                  |
# |-----------------------------|-------------------------------------------------|
# | os, glob, pathlib           | Locate input files robustly; build output paths  |
# | warnings                    | Silence cosmetic library warnings in reports     |
# | numpy                       | Vectorised maths: ratios, log transforms, IQR    |
# | pandas                      | Tabular loading, joining, cleaning, summaries    |
# | matplotlib                  | Base plotting engine; figure saving              |
# | seaborn                     | Statistical plots (KDE, violin, heatmap, pairs)  |
# | scipy.stats                 | Mann-Whitney U and chi-square tests (EDA only)   |
# | sklearn.model_selection     | Stratified split, stratified CV                  |
# | sklearn.pipeline / compose  | Pipeline + ColumnTransformer: leakage-safe prep  |
# | sklearn.impute              | Median / mode imputation fitted on train only    |
# | sklearn.preprocessing       | Log transform, scaling, one-hot encoding         |
# | sklearn.linear_model        | LogisticRegression baseline                      |
# | sklearn.metrics             | Full clinical-style evaluation metric set        |
# | sklearn (version)           | Reproducibility record                           |

import os
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import sklearn
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    log_loss,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

warnings.filterwarnings("ignore")

# ---- Reproducibility --------------------------------------------------------
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ---- Display options --------------------------------------------------------
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

# ---- Visual identity (one palette for the whole report) ---------------------
# Blue = Liver Patient (positive class), Orange = Non-Liver Patient.
# Colour follows the entity everywhere, so a reader never has to re-learn it.
CLR_POS = "#257de0"
CLR_NEG = "#f47230"
CLR_NEUTRAL = "#8c8c8c"
STATUS_PALETTE = {"Liver Patient": CLR_POS, "Non-Liver Patient": CLR_NEG}
STATUS_ORDER = ["Liver Patient", "Non-Liver Patient"]

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 130,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#e6e6e6",
})

# ---- Output folders ---------------------------------------------------------
OUTPUT_DIR = Path("outputs")
FIG_DIR = OUTPUT_DIR / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)


def show_and_save(fig, name):
    """Save every figure to outputs/figures (for the report) and display it."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.show()
    plt.close(fig)


def banner(title):
    """Print a consistent section header in the run log."""
    print("\n" + "=" * 79)
    print(title)
    print("=" * 79)


# Decision log: every material data or modelling decision is appended here and
# exported in CELL 32. This is the "data-quality and decision log" required by
# the milestone submission guidelines.
DECISION_LOG = []


def log_decision(area, decision, rationale, impact=""):
    DECISION_LOG.append(
        {"Step": len(DECISION_LOG) + 1, "Area": area, "Decision": decision,
         "Rationale": rationale, "Impact": impact}
    )


banner("ENVIRONMENT / REPRODUCIBILITY RECORD")
print(f"pandas       : {pd.__version__}")
print(f"numpy        : {np.__version__}")
print(f"scikit-learn : {sklearn.__version__}")
print(f"seaborn      : {sns.__version__}")
print(f"matplotlib   : {matplotlib.__version__}")
print(f"random_state : {RANDOM_STATE}")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The toolset is deliberately standard (pandas / numpy / matplotlib / seaborn /
# scikit-learn) so that any reviewer can re-run the analysis without special
# infrastructure. Library versions and the random seed are printed above so
# results are reproducible, which the rubric (T5.4) explicitly asks for. A
# decision log is initialised now and filled throughout the notebook.

# =============================================================================
# CELL 4: DATA LOADING
# =============================================================================
"""
DATA LOADING  (Rubric T1.1, T1.2)
---------------------------------
The milestone brief warns: "Do not assume that every file contains a
patient-level record; inspect each file and document its role before joining."
We therefore load each file separately and report its shape, columns, dtypes,
memory usage and sample records before any merge.

File location is resolved with a tolerant pattern match, so the notebook works
whether files are named with spaces ("Liver Patient Dataset.csv") or with
underscores / prefixes.
"""

DATA_DIR = Path(os.environ.get("LIVER_DATA_DIR", "."))
SEARCH_DIRS = [DATA_DIR, Path("."), Path("data"), Path("/mnt/user-data/uploads")]


def find_file(pattern):
    """Return the first file matching a glob pattern in the known folders."""
    for folder in SEARCH_DIRS:
        hits = sorted(glob.glob(str(folder / pattern)))
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(
        f"No file matching '{pattern}' found in {[str(d) for d in SEARCH_DIRS]}. "
        "Set LIVER_DATA_DIR to the folder containing the data files."
    )


PATH_PATIENT = find_file("*Liver*Patient*Dataset*.csv")
PATH_STATUS = find_file("*Status*.xlsx")
PATH_CITY = find_file("*City*name*state*.xlsx")
PATH_STATE = find_file("*State*code*name*.xlsx")

# The patient CSV header contains non-breaking spaces (byte 0xA0), which are
# not valid UTF-8 on their own, so the file is read as latin-1.
patient_raw = pd.read_csv(PATH_PATIENT, encoding="latin-1")
status_raw = pd.read_excel(PATH_STATUS)
city_raw = pd.read_excel(PATH_CITY)
state_raw = pd.read_excel(PATH_STATE)

raw_files = {
    "Liver Patient Dataset.csv": patient_raw,
    "Status.xlsx": status_raw,
    "Cityname_statecode.xlsx": city_raw,
    "Statecode_name.xlsx": state_raw,
}

banner("FILE INVENTORY")
inventory = pd.DataFrame([
    {
        "File": name,
        "Rows": df.shape[0],
        "Columns": df.shape[1],
        "Memory (KB)": round(df.memory_usage(deep=True).sum() / 1024, 1),
        "Column names": ", ".join(map(repr, df.columns)),
    }
    for name, df in raw_files.items()
])
print(inventory.to_string(index=False))

for name, df in raw_files.items():
    banner(f"{name}  ->  shape {df.shape}, {df.shape[1]} columns")
    print("Data types:")
    print(df.dtypes.to_string())
    print("\nHead (first 5 rows):")
    print(df.head().to_string())
    print("\nRandom sample (5 rows, seed 42):")
    print(df.sample(min(5, len(df)), random_state=RANDOM_STATE).to_string())

hidden_char_cols = [c for c in patient_raw.columns if c != c.strip() or "\xa0" in c]
print(f"\nColumns containing hidden / leading whitespace: {hidden_char_cols}")

# File roles (documented as the brief requires)
FILE_ROLES = pd.DataFrame([
    ["Liver Patient Dataset.csv", "Patient-level fact table (features)", "ID"],
    ["Status.xlsx", "Patient-level target table", "ID (1:1 with patients)"],
    ["Cityname_statecode.xlsx", "Reference lookup, NOT patient-level",
     "City Code (m:1 from patients)"],
    ["Statecode_name.xlsx", "Reference lookup, NOT patient-level",
     "State Code (m:1 from patients / cities)"],
], columns=["File", "Role", "Join key / cardinality"])
print("\nDocumented file roles:")
print(FILE_ROLES.to_string(index=False))

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# * The patient file has 30,677 rows x 13 columns; Status.xlsx has the same
#   30,677 rows x 2 columns. The two lookups are small reference tables
#   (29 cities, 36 states), not patient records.
# * The raw CSV header has quality defects: three column names start with a
#   hidden non-breaking space ("\xa0Alkphos ...", "\xa0Sgpt ...",
#   "\xa0ALB ...") and one is misspelt ("Total Protiens"). Left untreated,
#   these break code that refers to columns by name.
# * The patient file is small in memory (a few MB), so the full dataset can be
#   analysed in memory with no sampling except for the pair plot.

# =============================================================================
# CELL 5: DATA DICTIONARY AND DATA UNDERSTANDING
# =============================================================================
"""
DATA DICTIONARY
---------------
Raw column names are long, inconsistent and contain hidden characters. We map
each to a short, analysis-friendly name and document its meaning and why it
matters. The clinical descriptions are general educational context only.
"""

COLUMN_MAP = {
    "ID": "ID",
    "Age of the patient": "Age",
    "Gender of the patient": "Gender",
    "Total Bilirubin": "TB",
    "Direct Bilirubin": "DB",
    "Alkphos Alkaline Phosphotase": "Alkphos",
    "Sgpt Alamine Aminotransferase": "Sgpt",
    "Sgot Aspartate Aminotransferase": "Sgot",
    "Total Protiens": "TP",
    "ALB Albumin": "ALB",
    "A/G Ratio Albumin and Globulin Ratio": "AG_Ratio",
    "City_Code": "City_Code",
    "State_Code": "State_Code",
}


def clean_header(col):
    """Remove non-breaking / surrounding spaces from a header."""
    return col.replace("\xa0", " ").strip()


dictionary_rows = [
    ("ID", "Identifier", "Pseudonymous patient identifier (ID_nnnnn).",
     "Join key only. Excluded from modelling (no predictive meaning; privacy)."),
    ("Age", "Numeric (years)", "Patient age at test.",
     "Demographic context; liver disease risk varies across the life course."),
    ("Gender", "Categorical", "Recorded gender (Male / Female).",
     "Demographic context and fairness subgroup."),
    ("TB", "Numeric (mg/dL)", "Total bilirubin: haem breakdown product cleared "
     "by the liver.", "High values are a classic marker of impaired clearance "
     "(jaundice)."),
    ("DB", "Numeric (mg/dL)", "Direct (conjugated) bilirubin - the fraction "
     "processed by the liver.", "Helps separate hepatic / obstructive patterns "
     "from pre-hepatic ones."),
    ("Alkphos", "Numeric (IU/L)", "Alkaline phosphatase enzyme.",
     "Raised in bile-flow (cholestatic) problems; also bone-related."),
    ("Sgpt", "Numeric (IU/L)", "SGPT / ALT (alanine aminotransferase).",
     "Fairly liver-specific marker of liver-cell injury."),
    ("Sgot", "Numeric (IU/L)", "SGOT / AST (aspartate aminotransferase).",
     "Liver-cell injury marker; also found in muscle and heart."),
    ("TP", "Numeric (g/dL)", "Total serum protein (albumin + globulins).",
     "Reflects synthetic function and immune activity."),
    ("ALB", "Numeric (g/dL)", "Serum albumin, made by the liver.",
     "Low values can reflect reduced synthetic function."),
    ("AG_Ratio", "Numeric (ratio)", "Albumin / globulin ratio.",
     "A low ratio can accompany chronic liver disease."),
    ("City_Code", "Categorical code", "Encoded city (CT01-CT29).",
     "Geographic context; decoded via lookup. Candidate for exclusion."),
    ("State_Code", "Categorical code", "Encoded state (ST01-ST36).",
     "Geographic context; decoded via lookup. Candidate for exclusion."),
    ("Status", "Categorical code (target)", "1 = Liver Patient; "
     "2 = Non-Liver Patient (from Status.xlsx).",
     "Supervised-learning target. Re-encoded to Target (1 = liver patient)."),
]
data_dictionary = pd.DataFrame(
    dictionary_rows,
    columns=["Column Name", "Data Type", "Business Meaning", "Importance"],
)
raw_name_lookup = {v: k for k, v in COLUMN_MAP.items()}
data_dictionary.insert(
    1, "Raw Column Name",
    data_dictionary["Column Name"].map(raw_name_lookup).fillna("(Status.xlsx)"),
)
data_dictionary.insert(
    3, "Pandas dtype (raw)",
    [str(patient_raw.rename(columns=clean_header).rename(columns=COLUMN_MAP)
         [c].dtype) if c != "Status" else str(status_raw["Status"].dtype)
     for c in data_dictionary["Column Name"]],
)

banner("DATA DICTIONARY")
print(data_dictionary.to_string(index=False))

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The dataset combines three kinds of information: demographics (Age, Gender),
# a standard liver function test panel (8 lab values), and geography (City,
# State codes). Only Status is the outcome. The dictionary makes explicit,
# before any modelling, which columns are identifiers (ID), which are
# candidate predictors, and which are contextual and may not belong in a model
# (geography). Short names (TB, DB, Sgpt ...) are used from here on.

# =============================================================================
# CELL 6: DATA QUALITY ASSESSMENT
# =============================================================================
"""
DATA QUALITY ASSESSMENT  (Rubric T1.3)
--------------------------------------
Checks performed on the raw patient file (after header repair only, so the
checks describe the data as supplied):
  1. Missing values - count and percentage per column, rows affected
  2. Duplicates - IDs, full records, records identical except for ID
  3. Data-type validation - every lab value numeric, Age integer-valued
  4. Category consistency - Gender labels, code formats, lookup text case
  5. Plausibility - impossible or implausible values (domain rules)
"""

pq = patient_raw.rename(columns=clean_header).rename(columns=COLUMN_MAP)
NUM_COLS = ["Age", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "AG_Ratio"]
LAB_COLS = ["TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "AG_Ratio"]

# ---- 1. Missing values ------------------------------------------------------
missing = pd.DataFrame({
    "Missing Count": pq.isna().sum(),
    "Missing %": (pq.isna().mean() * 100).round(2),
}).sort_values("Missing Count", ascending=False)
rows_with_missing = int(pq.isna().any(axis=1).sum())

banner("1. MISSING VALUE ANALYSIS")
print(missing.to_string())
print(f"\nRows with at least one missing value: {rows_with_missing:,} "
      f"({rows_with_missing / len(pq):.2%} of rows)")
print(f"Total missing cells: {int(pq.isna().sum().sum()):,} "
      f"({pq.isna().sum().sum() / pq.size:.2%} of all cells)")

fig, ax = plt.subplots(figsize=(9, 4))
m_plot = missing[missing["Missing Count"] > 0]
ax.barh(m_plot.index[::-1], m_plot["Missing %"][::-1], color=CLR_POS, height=0.6)
for y, v in enumerate(m_plot["Missing %"][::-1]):
    ax.text(v + 0.05, y, f"{v:.2f}%", va="center", fontsize=9)
ax.set_xlabel("% of rows missing")
ax.set_title("Missing values by column (raw patient file)")
show_and_save(fig, "06_missing_values")

# ---- 2. Duplicates ----------------------------------------------------------
dup_ids = int(pq["ID"].duplicated().sum())
dup_full = int(pq.duplicated().sum())
non_id_cols = [c for c in pq.columns if c != "ID"]
dup_excl_id = int(pq.duplicated(subset=non_id_cols).sum())
clinical_profile_cols = NUM_COLS + ["Gender"]
dup_clinical = int(pq.duplicated(subset=clinical_profile_cols).sum())

banner("2. DUPLICATE ANALYSIS")
print(f"Duplicate IDs                                   : {dup_ids:,}")
print(f"Fully identical rows (incl. ID)                 : {dup_full:,}")
print(f"Rows identical on every column except ID        : {dup_excl_id:,}")
print(f"Rows repeating an earlier clinical profile      : {dup_clinical:,} "
      f"({dup_clinical / len(pq):.1%})")
print("  (clinical profile = Age + Gender + 8 lab values, ignoring ID/geo)")

# ---- 3. Data-type validation ------------------------------------------------
banner("3. DATA TYPE VALIDATION")
dtype_check = pd.DataFrame({
    "Expected": ["string"] + ["numeric"] * 9 + ["string"] * 3,
    "Actual": [str(pq[c].dtype) for c in pq.columns],
}, index=pq.columns)
dtype_check["Valid"] = [
    pd.api.types.is_numeric_dtype(pq[c]) if exp == "numeric"
    else not pd.api.types.is_numeric_dtype(pq[c])
    for c, exp in zip(pq.columns, dtype_check["Expected"])
]
print(dtype_check.to_string())
age_non_int = int((pq["Age"].dropna() % 1 != 0).sum())
print(f"\nAge values that are not whole years: {age_non_int}")

# ---- 4. Category consistency ------------------------------------------------
banner("4. CATEGORY CONSISTENCY")
print("Gender labels (incl. missing):")
print(pq["Gender"].value_counts(dropna=False).to_string())
city_fmt_ok = pq["City_Code"].astype(str).str.fullmatch(r"CT\d{2}").all()
state_fmt_ok = pq["State_Code"].astype(str).str.fullmatch(r"ST\d{2}").all()
print(f"\nCity_Code all match 'CTnn' pattern : {city_fmt_ok}")
print(f"State_Code all match 'STnn' pattern: {state_fmt_ok}")
lower_city_names = city_raw.loc[
    city_raw["City name"].str.strip() != city_raw["City name"].str.strip().str.title(),
    "City name"].tolist()
print(f"City names not in title case in lookup: {lower_city_names}")

# ---- 5. Plausibility checks -------------------------------------------------
banner("5. PLAUSIBILITY / CONSISTENCY CHECKS")
implied_ag = pq["ALB"] / (pq["TP"] - pq["ALB"])
plaus_rules = {
    "Age outside 0-110 years": ((pq["Age"] < 0) | (pq["Age"] > 110)).sum(),
    "Any lab value <= 0": (pq[LAB_COLS] <= 0).any(axis=1).sum(),
    "Direct bilirubin > Total bilirubin": (pq["DB"] > pq["TB"]).sum(),
    "Albumin >= Total protein": (pq["ALB"] >= pq["TP"]).sum(),
    "Reported A/G differs from ALB/(TP-ALB) by > 0.2":
        ((implied_ag - pq["AG_Ratio"]).abs() > 0.2).sum(),
    "Sgot (AST) > 1,000 IU/L (extreme, plausible in acute injury)":
        (pq["Sgot"] > 1000).sum(),
    "Sgpt (ALT) > 1,000 IU/L (extreme, plausible in acute injury)":
        (pq["Sgpt"] > 1000).sum(),
    "Total bilirubin > 20 mg/dL (extreme)": (pq["TB"] > 20).sum(),
}
plaus = pd.DataFrame({"Records flagged": pd.Series(plaus_rules).astype(int)})
plaus["% of rows"] = (plaus["Records flagged"] / len(pq) * 100).round(2)
print(plaus.to_string())

# ---- Data Quality Assessment Report ----------------------------------------
dq_report = pd.DataFrame([
    ["Completeness", "Missing values in 11 of 13 columns",
     f"{rows_with_missing:,} rows ({rows_with_missing / len(pq):.1%})",
     "Medium", "Impute inside the training pipeline (median / mode)"],
    ["Uniqueness", "Records identical except for ID",
     f"{dup_excl_id:,} rows", "Medium", "Remove (keep first occurrence)"],
    ["Uniqueness", "Repeated clinical profiles across different IDs / cities",
     f"{dup_clinical:,} rows ({dup_clinical / len(pq):.1%})", "High",
     "Keep, but quantify train/test overlap (leakage risk, CELL 21)"],
    ["Validity", "Hidden \\xa0 characters and misspelling in headers",
     f"{len(hidden_char_cols)} columns", "Low", "Standardise names"],
    ["Validity", "Direct bilirubin greater than total bilirubin",
     f"{int(plaus_rules['Direct bilirubin > Total bilirubin']):,} rows", "Medium",
     "Set DB to missing; impute in pipeline"],
    ["Consistency", "A/G ratio inconsistent with ALB and TP",
     f"{int(plaus_rules['Reported A/G differs from ALB/(TP-ALB) by > 0.2']):,} rows",
     "Low", "Keep reported value; add a flag column"],
    ["Consistency", "Lower-case city name in lookup", f"{lower_city_names}",
     "Low", "Title-case standardisation"],
    ["Validity", "Extreme but clinically possible lab values", "See CELL 14",
     "Low", "Keep; log-transform skewed labs"],
], columns=["Dimension", "Issue", "Extent", "Severity", "Treatment"])

banner("DATA QUALITY ASSESSMENT REPORT")
print(dq_report.to_string(index=False))

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Written observations:
# 1. Completeness is good but not perfect. Missingness per column is low
#    (0.01% for Age up to 2.93% for Gender), but because gaps fall on
#    different rows, about 11.5% of rows have at least one missing value.
#    Dropping incomplete rows would throw away more than one record in ten,
#    so imputation is the better strategy.
# 2. There are 602 rows that are identical to another row on every field
#    except ID. These look like copy errors and are removed.
# 3. More important: more than a third of rows (11,312; 36.9%) repeat a clinical
#    profile (same age, gender and all eight lab values) that already appears
#    under a different ID and city. This pattern is typical of a dataset that
#    has been enlarged from a smaller source by replication. It is not an
#    error to fix, but it means identical patients can land in both the
#    training and test sets, which would make test metrics look better than
#    real-world performance. We quantify this explicitly in CELL 21.
# 4. 134 rows report direct bilirubin above total bilirubin, which is
#    physiologically impossible (direct is a component of total). These DB
#    values are treated as invalid.
# 5. Category labels are clean: Gender has only "Male" / "Female" (plus
#    missing), and all codes follow the CTnn / STnn format. One lookup city
#    name ("kanpur") is lower case.
# 6. All lab values are positive and every Age is a whole number between
#    4 and 90, so no type coercion is needed.

# =============================================================================
# CELL 7: DATA INTEGRATION
# =============================================================================
"""
DATA INTEGRATION  (Rubric T1.2, T1.4, T3.1)
-------------------------------------------
Join plan:
  Patients --(ID, 1:1)--> Status
  Patients --(City_Code -> City Code, m:1)--> City lookup
  Patients --(State_Code -> State Code, m:1)--> State lookup

Before merging we check, for every key: uniqueness, duplicates, missing keys,
and the expected cardinality. pandas' `validate=` argument enforces the
cardinality during the merge and `indicator=True` gives match diagnostics.
"""

status = status_raw.copy()
status["ID"] = status["ID"].astype(str).str.strip()
city_lkp = city_raw.copy()
city_lkp.columns = ["City_Code", "City_State_Code", "City_Name"]
state_lkp = state_raw.copy()
state_lkp.columns = ["State_Code", "State_Name"]
for frame in (city_lkp, state_lkp):
    for c in frame.columns:
        frame[c] = frame[c].astype(str).str.strip()

# ---- Key diagnostics --------------------------------------------------------
def key_profile(df, key, table):
    return {
        "Table": table, "Key": key, "Rows": len(df),
        "Distinct keys": df[key].nunique(),
        "Duplicate keys": int(df[key].duplicated().sum()),
        "Missing keys": int(df[key].isna().sum()),
        "Unique?": df[key].is_unique,
    }


key_report = pd.DataFrame([
    key_profile(pq, "ID", "Patients"),
    key_profile(status, "ID", "Status"),
    key_profile(city_lkp, "City_Code", "City lookup"),
    key_profile(state_lkp, "State_Code", "State lookup"),
])
banner("JOIN KEY DIAGNOSTICS")
print(key_report.to_string(index=False))

ids_p, ids_s = set(pq["ID"]), set(status["ID"])
print(f"\nPatient IDs without a Status      : {len(ids_p - ids_s)}")
print(f"Status IDs without a patient      : {len(ids_s - ids_p)}")
print(f"IDs in identical row order        : "
      f"{(pq['ID'].values == status['ID'].values).all()}")
print(f"Status values present             : "
      f"{sorted(status['Status'].unique().tolist())}")

# ---- Status mapping verification (T1.4) --------------------------------------
STATUS_MAP = {1: "Liver Patient", 2: "Non-Liver Patient"}
TARGET_MAP = {1: 1, 2: 0}
invalid_status = status.loc[~status["Status"].isin(STATUS_MAP), "ID"].tolist()
print(f"Status codes outside {{1, 2}}       : {len(invalid_status)} {invalid_status[:5]}")

# ---- Merges with cardinality validation -------------------------------------
m1 = pq.merge(status, on="ID", how="outer", validate="one_to_one", indicator=True)
merge1_stats = m1["_merge"].value_counts()
m1 = m1[m1["_merge"] == "both"].drop(columns="_merge")

m2 = m1.merge(city_lkp, on="City_Code", how="left", validate="many_to_one",
              indicator=True)
merge2_stats = m2["_merge"].value_counts()
m2 = m2.drop(columns="_merge")

m3 = m2.merge(state_lkp, on="State_Code", how="left", validate="many_to_one",
              indicator=True)
merge3_stats = m3["_merge"].value_counts()
integrated = m3.drop(columns="_merge")

city_state_mismatch = int((integrated["State_Code"] != integrated["City_State_Code"]).sum())

orphan_cities = sorted(set(city_lkp["City_Code"]) - set(pq["City_Code"]))
orphan_states = sorted(set(state_lkp["State_Code"]) - set(pq["State_Code"]))
lookup_city_states_unknown = sorted(set(city_lkp["City_State_Code"]) -
                                    set(state_lkp["State_Code"]))

integration_report = pd.DataFrame([
    ["Patients <-> Status (ID)", "1:1",
     f"{merge1_stats.get('both', 0):,}",
     f"{merge1_stats.get('both', 0) / len(pq):.2%}",
     f"{merge1_stats.get('left_only', 0)} / {merge1_stats.get('right_only', 0)}"],
    ["Patients -> City lookup", "m:1",
     f"{merge2_stats.get('both', 0):,}",
     f"{merge2_stats.get('both', 0) / len(m2):.2%}",
     f"{merge2_stats.get('left_only', 0)} unmatched"],
    ["Patients -> State lookup", "m:1",
     f"{merge3_stats.get('both', 0):,}",
     f"{merge3_stats.get('both', 0) / len(m3):.2%}",
     f"{merge3_stats.get('left_only', 0)} unmatched"],
    ["Patient State_Code == City's State Code", "consistency",
     f"{len(integrated) - city_state_mismatch:,}",
     f"{1 - city_state_mismatch / len(integrated):.2%}",
     f"{city_state_mismatch} conflicts"],
], columns=["Join", "Cardinality", "Matched rows", "Match rate",
            "Unmatched (left / right)"])

banner("DATA INTEGRATION REPORT")
print(integration_report.to_string(index=False))
print(f"\nOrphan city lookup entries (no patients) : {orphan_cities or 'None'}")
print(f"Orphan state lookup entries (no patients): {len(orphan_states)} -> "
      f"{', '.join(state_lkp.set_index('State_Code').loc[orphan_states, 'State_Name'])}")
print(f"City-lookup state codes missing from state lookup: "
      f"{lookup_city_states_unknown or 'None'}")
print(f"Integrated shape: {integrated.shape}")

log_decision("Integration", "Joined Status on ID (1:1); decoded City and State "
             "via m:1 left joins with pandas validate=",
             "Brief requires checking keys and cardinality before merging",
             "100% match on every join; 0 city/state conflicts")
log_decision("Target", "Status 1 -> Target 1 (Liver Patient, POSITIVE class); "
             "Status 2 -> Target 0 (Non-Liver Patient)",
             "Positive class must be the condition we want to detect so that "
             "recall = share of liver patients found", "Used in all metrics")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Findings:
# * Every key is unique and non-missing on the "one" side of each join.
#   All 30,677 patient IDs have exactly one Status record and vice versa
#   (match rate 100%, zero unmatched or ambiguous IDs), and the two files are
#   even in the same row order.
# * Status contains only the codes 1 and 2. The mapping 1 = Liver Patient,
#   2 = Non-Liver Patient is confirmed, and for modelling it is re-encoded to
#   Target = 1 (liver patient, positive class) / 0 (non-liver patient).
# * All 29 city codes and all 18 state codes used by patients resolve in the
#   lookups (100% match). Every patient's State_Code agrees with the state
#   implied by their city, so the geography is internally consistent.
# * Orphans: none of the 29 cities are unused, but 18 of the 36 states in the
#   state lookup have no patients. These are harmless reference rows; they
#   simply show that the data covers 18 states, which matters when talking
#   about how representative the data is.

# =============================================================================
# CELL 8: DATA CLEANING
# =============================================================================
"""
DATA CLEANING  (Rubric T1.3, T3.2)
----------------------------------
Principle: clean what is objectively wrong *before* the split (it does not use
information from other rows, so it cannot leak), but leave anything that is
*learned from the data* (imputation values, scaling parameters) to the
training pipeline in CELL 18, where it is fitted on training rows only.

Steps
  C1  Standardise text: strip whitespace, title-case Gender and City_Name,
      upper-case codes.
  C2  Remove rows identical on every column except ID (keep first).
  C3  Invalid value rule: DB > TB is impossible -> set DB to NaN.
  C4  Flag (do not change) A/G ratios inconsistent with ALB / (TP - ALB).
  C5  Range checks re-run after cleaning (Age 0-110, labs > 0).
  C6  Missing values are LEFT as NaN here and imputed inside the pipeline
      (median for numeric, mode for Gender). Rationale in CELL 18.
  C7  Create readable target label and binary target.

Assumptions
  A1  The 602 non-ID duplicates are data-entry / extraction duplicates and
      not genuinely different patients.
  A2  When DB > TB, the TB value is more likely to be right than DB (TB is the
      headline measurement); only DB is nulled.
  A3  Reported A/G ratio is kept because the lab may calculate it from more
      precise underlying values than those stored.
"""

before = integrated.copy()
clean = integrated.copy()

# C1 - text standardisation
for c in ["ID", "Gender", "City_Code", "State_Code", "City_Name", "State_Name"]:
    clean[c] = clean[c].astype("string").str.strip()
clean["Gender"] = clean["Gender"].str.title()
clean["City_Name"] = clean["City_Name"].str.title()
clean["City_Code"] = clean["City_Code"].str.upper()
clean["State_Code"] = clean["State_Code"].str.upper()
clean = clean.drop(columns=["City_State_Code"])  # verified identical to State_Code
# Convert pandas' nullable string dtype back to plain object with np.nan so
# that scikit-learn imputers handle missing values consistently across
# pandas versions (pd.NA is not supported by SimpleImputer).
for c in ["ID", "Gender", "City_Code", "State_Code", "City_Name", "State_Name"]:
    clean[c] = clean[c].astype(object).where(clean[c].notna(), np.nan)

# C2 - duplicates
dup_mask = clean.duplicated(subset=[c for c in clean.columns if c != "ID"],
                            keep="first")
removed_dup_ids = clean.loc[dup_mask, "ID"].tolist()
clean = clean.loc[~dup_mask].reset_index(drop=True)

# C3 - impossible DB > TB
invalid_db_mask = clean["DB"] > clean["TB"]
n_invalid_db = int(invalid_db_mask.sum())
clean.loc[invalid_db_mask, "DB"] = np.nan

# C4 - A/G consistency flag
implied = clean["ALB"] / (clean["TP"] - clean["ALB"])
clean["AG_Inconsistent_Flag"] = ((implied - clean["AG_Ratio"]).abs() > 0.2).astype(int)

# C5 - range checks after cleaning
assert clean["Age"].dropna().between(0, 110).all(), "Age out of range"
assert not (clean[LAB_COLS] <= 0).any().any(), "Non-positive lab value"
assert not (clean["DB"] > clean["TB"]).any(), "DB > TB remains"

# C7 - target
clean["Status_Label"] = clean["Status"].map(STATUS_MAP)
clean["Target"] = clean["Status"].map(TARGET_MAP).astype(int)

column_order = (["ID", "Age", "Gender"] + LAB_COLS +
                ["City_Code", "City_Name", "State_Code", "State_Name",
                 "AG_Inconsistent_Flag", "Status", "Status_Label", "Target"])
clean = clean[column_order]


def summarise(df, label):
    return {
        "Dataset": label,
        "Rows": len(df),
        "Columns": df.shape[1],
        "Missing cells": int(df.isna().sum().sum()),
        "Rows with any missing": int(df.drop(columns=["City_State_Code"],
                                             errors="ignore").isna().any(axis=1).sum()),
        "Non-ID duplicate rows": int(df.duplicated(
            subset=[c for c in df.columns if c != "ID"]).sum()),
        "DB > TB rows": int((df["DB"] > df["TB"]).sum()),
        "Lower-case city names": int((df["City_Name"].astype(str) !=
                                      df["City_Name"].astype(str).str.title()).sum()),
        "Headers with hidden chars": len(hidden_char_cols) if label == "Before" else 0,
    }


before_after = pd.DataFrame([summarise(before, "Before"),
                             summarise(clean, "After")]).set_index("Dataset").T
banner("BEFORE vs AFTER CLEANING")
print(before_after.to_string())
print(f"\nDuplicate rows removed : {len(removed_dup_ids):,}")
print(f"DB values nulled (DB>TB): {n_invalid_db:,}")
print(f"A/G inconsistency flags : {int(clean['AG_Inconsistent_Flag'].sum()):,}")
print(f"Final cleaned shape     : {clean.shape}")
print("\nMissing values remaining (to be imputed in the training pipeline):")
print(clean[["Age", "Gender"] + LAB_COLS].isna().sum().to_string())

log_decision("Cleaning", "Standardised headers (removed \\xa0, short names) "
             "and text case", "Hidden characters break code; 'kanpur' case "
             "inconsistency", "No data values changed")
log_decision("Cleaning", f"Removed {len(removed_dup_ids)} rows identical on all "
             "fields except ID", "Assumed extraction duplicates (A1)",
             f"Rows {len(before):,} -> {len(clean):,}")
log_decision("Cleaning", f"Set DB to missing in {n_invalid_db} rows where DB > TB",
             "Direct bilirubin is a component of total; DB > TB is impossible (A2)",
             "Values imputed in pipeline")
log_decision("Cleaning", "Kept reported A/G ratio, added AG_Inconsistent_Flag",
             "Lab may compute A/G from unrounded inputs (A3)",
             f"{int(clean['AG_Inconsistent_Flag'].sum())} rows flagged")
log_decision("Missing values", "Did NOT impute before the split; median (numeric) "
             "and mode (Gender) imputation fitted on training data only",
             "Prevents information from the test set leaking into training",
             "See CELL 18")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Cleaning was deliberately conservative: we only changed values that were
# objectively wrong, and recorded every change in the decision log.
# * 602 duplicate records were removed (30,677 -> 30,075 rows).
# * 130 impossible direct-bilirubin values were set to missing rather than
#   guessed (134 in the raw file; 4 sat in rows already removed as
#   duplicates), so the training pipeline can impute them consistently.
# * 467 rows carry the A/G inconsistency flag for transparency.
# * Text and headers are now consistent ("Kanpur", no hidden characters).
# * Remaining gaps (a few percent per column) are intentionally left for the
#   leakage-safe imputation in CELL 18. The cleaned table is exported in
#   CELL 32 together with a full decision log.

# =============================================================================
# CELL 9: EDA OVERVIEW
# =============================================================================
"""
EDA OVERVIEW  (Rubric T2.1)
---------------------------
Descriptive statistics for every numeric variable, with skewness and
kurtosis, plus a robust view (median and IQR) because the lab values are
heavily right-skewed and means alone would mislead.
"""

desc = clean[NUM_COLS].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
desc["IQR"] = desc["75%"] - desc["25%"]
desc["Skewness"] = clean[NUM_COLS].skew()
desc["Kurtosis"] = clean[NUM_COLS].kurt()
desc["Mean/Median"] = desc["mean"] / desc["50%"]
desc["Missing"] = clean[NUM_COLS].isna().sum()

banner("DATASET OVERVIEW")
print(f"Patients (after cleaning): {len(clean):,}")
print(f"Numeric features         : {len(NUM_COLS)}  |  Categorical: Gender, City, State")
print(f"Cities / States covered  : {clean['City_Code'].nunique()} / "
      f"{clean['State_Code'].nunique()}")
print("\nClass distribution:")
print(clean["Status_Label"].value_counts().to_frame("Count")
      .assign(Percent=lambda d: (d["Count"] / d["Count"].sum() * 100).round(2))
      .to_string())

banner("FEATURE SUMMARY - DESCRIPTIVE STATISTICS")
print(desc.round(2).to_string())

skew_class = pd.cut(desc["Skewness"].abs(), [-0.01, 0.5, 1, np.inf],
                    labels=["Approximately symmetric", "Moderate skew",
                            "Highly skewed"])
print("\nSkewness classification:")
print(pd.DataFrame({"Skewness": desc["Skewness"].round(2),
                    "Class": skew_class}).to_string())

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Business insights from the overview:
# * Centre and spread: median age is 45 (IQR 32-55), so this is mainly an
#   adult working-age population. Protein measures (TP, ALB) are close to
#   symmetric with means near medians.
# * The enzyme and bilirubin measures are strongly right-skewed: for Sgot the
#   mean (~111) is more than 2.5x the median (42), and its skewness is above
#   10. A small group of patients has extremely high values (Sgot max 4,929,
#   TB max 75). These are the patients with the most severe abnormal results,
#   so they are clinically meaningful rather than noise.
# * Range: minimum values are all positive and maximums are extreme but
#   possible in acute liver injury, so nothing is out of physical range after
#   the DB fix.
# * Implication: medians and IQRs, log scales on charts, and a log transform
#   in the model pipeline are required. Mean-based summaries would overstate
#   the "typical" patient's enzyme levels.

# =============================================================================
# CELL 10: TARGET VARIABLE ANALYSIS
# =============================================================================
"""
TARGET VARIABLE ANALYSIS  (Rubric T2.2)
---------------------------------------
Positive class: Liver Patient (Status = 1 -> Target = 1).
"""

target_counts = clean["Status_Label"].value_counts().reindex(STATUS_ORDER)
target_pct = target_counts / target_counts.sum() * 100
imbalance_ratio = target_counts.iloc[0] / target_counts.iloc[1]

banner("TARGET DISTRIBUTION")
print(pd.DataFrame({"Count": target_counts, "Percent": target_pct.round(2)}).to_string())
print(f"\nImbalance ratio (liver : non-liver) = {imbalance_ratio:.2f} : 1")
print(f"Majority-class baseline accuracy (always predict 'liver patient') = "
      f"{target_pct.iloc[0]:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(STATUS_ORDER, target_counts.values,
            color=[CLR_POS, CLR_NEG], width=0.55)
for i, (n, p) in enumerate(zip(target_counts.values, target_pct.values)):
    axes[0].text(i, n, f"{n:,}\n({p:.1f}%)", ha="center", va="bottom", fontsize=10)
axes[0].set_ylim(0, target_counts.max() * 1.18)
axes[0].set_ylabel("Patients")
axes[0].set_title("Status distribution (counts)")

axes[1].barh(["Share of patients"], [target_pct.iloc[0]], color=CLR_POS,
             label="Liver Patient", height=0.4)
axes[1].barh(["Share of patients"], [target_pct.iloc[1]], left=[target_pct.iloc[0]],
             color=CLR_NEG, label="Non-Liver Patient", height=0.4)
axes[1].text(target_pct.iloc[0] / 2, 0, f"{target_pct.iloc[0]:.1f}%", ha="center",
             va="center", color="white", fontweight="bold")
axes[1].text(target_pct.iloc[0] + target_pct.iloc[1] / 2, 0,
             f"{target_pct.iloc[1]:.1f}%", ha="center", va="center",
             color="white", fontweight="bold")
axes[1].set_xlim(0, 100)
axes[1].set_xlabel("% of patients")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False)
axes[1].set_title("Class percentages")
show_and_save(fig, "10_target_distribution")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Insights:
# * 71.4% of records are liver patients and 28.6% are not - a 2.5 : 1 ratio.
#   The data is moderately imbalanced, and in the opposite direction to real
#   life: in the general population liver disease is the minority.
# Implications:
# * A useless model that always says "liver patient" would already score
#   ~71% accuracy. Accuracy is therefore NOT a meaningful headline metric
#   here; recall, specificity, balanced accuracy, ROC-AUC and PR-AUC are.
# * Because the positive class is the majority, PR-AUC has a high floor
#   (~0.71 for a random model). PR-AUC must be judged against that floor.
# * Predicted probabilities reflect this sample's 71% prevalence, not a
#   real-world screening population. They must not be read as an
#   individual's real-world chance of disease.
# Recommendations:
# * Use stratified splitting and stratified cross-validation so every fold
#   keeps the 71/29 mix.
# * Handle imbalance inside the training workflow only (class_weight=
#   "balanced" in CELL 20), never by resampling the test set.

# =============================================================================
# CELL 11: DEMOGRAPHIC ANALYSIS
# =============================================================================
"""
DEMOGRAPHIC ANALYSIS  (Rubric T2.3)
-----------------------------------
Age and Gender versus disease status, with grouped summaries and simple
statistical tests. These are associations in this dataset only; they say
nothing about what causes liver disease.
"""

AGE_BINS = [0, 17, 29, 44, 59, 120]
AGE_LABELS = ["<18", "18-29", "30-44", "45-59", "60+"]
eda = clean.copy()
eda["Age_Group"] = pd.cut(eda["Age"], bins=AGE_BINS, labels=AGE_LABELS)
eda["Gender_Display"] = eda["Gender"].fillna("Not recorded")

# ---- Age ---------------------------------------------------------------------
age_by_status = eda.groupby("Status_Label")["Age"].describe()
mw_age = stats.mannwhitneyu(eda.loc[eda.Target == 1, "Age"].dropna(),
                            eda.loc[eda.Target == 0, "Age"].dropna())
banner("AGE BY STATUS")
print(age_by_status.round(2).to_string())
print(f"Mann-Whitney U p-value (age distributions differ?): {mw_age.pvalue:.4f}")

age_group_tbl = pd.crosstab(eda["Age_Group"], eda["Status_Label"])
age_group_tbl["Total"] = age_group_tbl.sum(axis=1)
age_group_tbl["% Liver Patient"] = (age_group_tbl["Liver Patient"] /
                                    age_group_tbl["Total"] * 100).round(1)
print("\nLiver-patient share by age group:")
print(age_group_tbl.to_string())

# ---- Gender ------------------------------------------------------------------
gender_tbl = pd.crosstab(eda["Gender_Display"], eda["Status_Label"])
gender_tbl["Total"] = gender_tbl.sum(axis=1)
gender_tbl["% Liver Patient"] = (gender_tbl["Liver Patient"] /
                                 gender_tbl["Total"] * 100).round(2)
chi2_g = stats.chi2_contingency(pd.crosstab(eda["Gender"], eda["Target"]))
banner("GENDER BY STATUS")
print(gender_tbl.to_string())
print(f"Chi-square p-value (gender vs status): {chi2_g[1]:.4f}")
print(f"Male : Female ratio in data = "
      f"{(eda.Gender == 'Male').sum() / (eda.Gender == 'Female').sum():.2f} : 1")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
sns.histplot(data=eda, x="Age", hue="Status_Label", hue_order=STATUS_ORDER,
             palette=STATUS_PALETTE, bins=30, multiple="layer", alpha=0.45,
             ax=axes[0, 0])
axes[0, 0].set_title("Age histogram by status")

sns.kdeplot(data=eda, x="Age", hue="Status_Label", hue_order=STATUS_ORDER,
            palette=STATUS_PALETTE, common_norm=False, linewidth=2, ax=axes[0, 1])
axes[0, 1].set_title("Age density by status (each class normalised)")

sns.countplot(data=eda, x="Gender_Display", hue="Status_Label",
              hue_order=STATUS_ORDER, palette=STATUS_PALETTE,
              order=["Male", "Female", "Not recorded"], ax=axes[1, 0])
axes[1, 0].set_title("Gender count by status")
axes[1, 0].set_xlabel("Gender")

axes[1, 1].bar(age_group_tbl.index.astype(str), age_group_tbl["% Liver Patient"],
               color=CLR_POS, width=0.6)
axes[1, 1].axhline(target_pct.iloc[0], color=CLR_NEUTRAL, ls="--", lw=1.5)
axes[1, 1].text(len(AGE_LABELS) - 0.5, target_pct.iloc[0] + 4,
                f"overall {target_pct.iloc[0]:.1f}%", ha="right",
                color="#444444", fontsize=9)
for i, v in enumerate(age_group_tbl["% Liver Patient"]):
    axes[1, 1].text(i, v - 7, f"{v:.1f}%", ha="center", fontsize=9,
                    color="white", fontweight="bold")
axes[1, 1].set_ylim(0, 100)
axes[1, 1].set_ylabel("% liver patients")
axes[1, 1].set_title("Liver-patient share by age group")
show_and_save(fig, "11_demographics")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Findings (associations only, not causes):
# * Age distributions of the two classes overlap almost completely; both
#   have a median of 45 (Mann-Whitney p = 0.45, no detectable difference).
#   The liver-patient share is flat across every age group (71.0%-71.7%),
#   including under-18s. Age alone carries essentially no signal here.
# * Men outnumber women roughly 2.8 : 1, but the liver-patient share is
#   practically identical for men (71.5%) and women (71.2%), chi-square
#   p = 0.64. Gender alone carries almost no signal here.
# * 896 cleaned records (about 3%) have no gender recorded. Their
#   liver-patient share (69.2%) is close to the rest, so missing gender does
#   not look strongly linked to the outcome.
# * Business reading: the demographic mix is skewed towards adult men, so
#   any model will have seen fewer women and children. That matters for
#   fairness (CELL 27) even though the outcome rates are similar.

# =============================================================================
# CELL 12: CLINICAL FEATURE ANALYSIS
# =============================================================================
"""
CLINICAL FEATURE ANALYSIS  (Rubric T2.4)
----------------------------------------
For each of the eight lab values we show: the overall histogram (log scale
where skewed), a boxplot by status, and a violin plot by status. We then
compare medians and test whether the distributions differ.
"""

CLINICAL_LABELS = {
    "TB": "Total Bilirubin (mg/dL)",
    "DB": "Direct Bilirubin (mg/dL)",
    "Alkphos": "Alkaline Phosphatase (IU/L)",
    "Sgpt": "SGPT / ALT (IU/L)",
    "Sgot": "SGOT / AST (IU/L)",
    "ALB": "Albumin (g/dL)",
    "TP": "Total Proteins (g/dL)",
    "AG_Ratio": "A/G Ratio",
}
SKEWED = ["TB", "DB", "Alkphos", "Sgpt", "Sgot"]

# ---- Histograms -------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), CLINICAL_LABELS):
    sns.histplot(data=eda, x=col, hue="Status_Label", hue_order=STATUS_ORDER,
                 palette=STATUS_PALETTE, bins=40, log_scale=col in SKEWED,
                 element="step", stat="density", common_norm=False, ax=ax,
                 legend=(col == "TB"))
    ax.set_title(CLINICAL_LABELS[col] + (" - log x" if col in SKEWED else ""),
                 fontsize=10)
    ax.set_xlabel("")
fig.suptitle("Distribution of liver function tests by status (density, each "
             "class normalised)", fontweight="bold")
show_and_save(fig, "12a_clinical_histograms")

# ---- Boxplots ---------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), CLINICAL_LABELS):
    sns.boxplot(data=eda, x="Status_Label", y=col, order=STATUS_ORDER,
                hue="Status_Label", hue_order=STATUS_ORDER, legend=False,
                palette=STATUS_PALETTE, width=0.5, fliersize=1.5, ax=ax)
    if col in SKEWED:
        ax.set_yscale("log")
    ax.set_title(CLINICAL_LABELS[col] + (" - log y" if col in SKEWED else ""),
                 fontsize=10)
    ax.set_xlabel("")
    ax.set_xticklabels(["Liver", "Non-liver"])
fig.suptitle("Boxplots by status", fontweight="bold")
show_and_save(fig, "12b_clinical_boxplots")

# ---- Violin plots (distribution shape) -------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), CLINICAL_LABELS):
    plot_vals = eda[[col, "Status_Label"]].dropna().copy()
    if col in SKEWED:
        plot_vals[col] = np.log10(plot_vals[col])
    sns.violinplot(data=plot_vals, x="Status_Label", y=col, order=STATUS_ORDER,
                   hue="Status_Label", hue_order=STATUS_ORDER, legend=False,
                   palette=STATUS_PALETTE, cut=0, inner="quartile", ax=ax)
    ax.set_title(("log10 " if col in SKEWED else "") + CLINICAL_LABELS[col],
                 fontsize=10)
    ax.set_xlabel("")
    ax.set_xticklabels(["Liver", "Non-liver"])
fig.suptitle("Violin plots by status", fontweight="bold")
show_and_save(fig, "12c_clinical_violins")

# ---- Grouped comparison table ----------------------------------------------
rows = []
for col in CLINICAL_LABELS:
    a = eda.loc[eda.Target == 1, col].dropna()
    b = eda.loc[eda.Target == 0, col].dropna()
    u = stats.mannwhitneyu(a, b)
    # Rank-biserial effect size: probability-based, robust to skew
    auc_like = u.statistic / (len(a) * len(b))
    rows.append({
        "Feature": col,
        "Median (Liver)": a.median(),
        "Median (Non-liver)": b.median(),
        "Median ratio": a.median() / b.median(),
        "IQR (Liver)": f"{a.quantile(.25):.1f}-{a.quantile(.75):.1f}",
        "IQR (Non-liver)": f"{b.quantile(.25):.1f}-{b.quantile(.75):.1f}",
        "Single-feature AUC": max(auc_like, 1 - auc_like),
        "Direction": "higher in liver" if auc_like > 0.5 else "lower in liver",
        "Mann-Whitney p": u.pvalue,
    })
clinical_compare = pd.DataFrame(rows).sort_values("Single-feature AUC",
                                                  ascending=False)
banner("CLINICAL FEATURES: LIVER vs NON-LIVER")
print(clinical_compare.round(3).to_string(index=False))

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Chart-by-chart interpretation (the table above gives the exact numbers):
# * Total and Direct Bilirubin - the clearest separation. The liver-patient
#   median TB (1.4) is about 1.75x the non-liver median (0.8), and the liver
#   group has a long tail into very high values. On a log scale the
#   non-liver distribution is tightly concentrated near normal levels.
# * SGPT (ALT) and SGOT (AST) - liver patients sit visibly higher
#   (medians roughly 41 vs 27 and 54 vs 29) and have far more extreme values.
#   SGOT shows the strongest single-feature separation of the enzymes.
# * Alkaline Phosphatase - shifted upward for liver patients (median ~230 vs
#   ~186) but with heavy overlap.
# * Albumin and A/G Ratio - modestly LOWER in liver patients (ALB median 3.0
#   vs 3.3), consistent with reduced synthetic function; overlap is large.
# * Total Proteins - essentially identical between classes; on its own it
#   adds almost nothing.
# * Overall: every lab marker overlaps substantially between the classes.
#   The best single marker reaches an AUC of only about 0.7, which tells us a
#   multi-feature model is needed and that perfect separation should not be
#   expected. "Statistically significant" p-values here mostly reflect the
#   very large sample, so we focus on effect sizes (median ratio, AUC).

# =============================================================================
# CELL 13: STATISTICAL ANALYSIS
# =============================================================================
"""
STATISTICAL ANALYSIS  (Rubric T2.5)
-----------------------------------
* Descriptive statistics by class
* Correlation matrix: Spearman (rank-based, robust to skew) as primary;
  Pearson on log-transformed labs for comparison
* Correlation heatmap
* Pair plot (stratified random sample of 1,500 rows for readability)
"""

banner("DESCRIPTIVE STATISTICS BY CLASS (median / mean)")
by_class = eda.groupby("Status_Label")[NUM_COLS].agg(["median", "mean"]).T
print(by_class.round(2).to_string())

corr_cols = NUM_COLS + ["Target"]
spearman = eda[corr_cols].corr(method="spearman")
log_frame = eda[corr_cols].copy()
log_frame[SKEWED] = np.log1p(log_frame[SKEWED])
pearson_log = log_frame.corr(method="pearson")

banner("SPEARMAN CORRELATION MATRIX")
print(spearman.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(17, 7))
diverging = sns.diverging_palette(30, 250, s=80, l=55, as_cmap=True)
for ax, mat, ttl in [(axes[0], spearman, "Spearman correlation"),
                     (axes[1], pearson_log, "Pearson correlation (log labs)")]:
    mask = np.triu(np.ones_like(mat, dtype=bool), k=1)
    sns.heatmap(mat, mask=mask, cmap=diverging, vmin=-1, vmax=1, center=0,
                annot=True, fmt=".2f", annot_kws={"size": 8}, linewidths=1,
                linecolor="white", square=True, cbar_kws={"shrink": 0.7}, ax=ax)
    ax.set_title(ttl)
show_and_save(fig, "13a_correlation_heatmaps")

pairs = (spearman.where(np.triu(np.ones(spearman.shape, dtype=bool), k=1))
         .stack().rename("rho").reset_index())
pairs["|rho|"] = pairs["rho"].abs()
print("\nStrongest pairwise relationships (Spearman, features only):")
print(pairs[(pairs.level_0 != "Target") & (pairs.level_1 != "Target")]
      .sort_values("|rho|", ascending=False).head(8).round(3).to_string(index=False))
print("\nCorrelation of each feature with Target (Spearman):")
print(spearman["Target"].drop("Target").sort_values().round(3).to_string())

pair_sample = (eda.dropna(subset=["TB", "Sgot", "Sgpt", "ALB", "Alkphos"])
               .groupby("Target", group_keys=False)
               .apply(lambda g: g.sample(frac=1500 / len(eda),
                                         random_state=RANDOM_STATE)))
pair_plot_df = pair_sample[["TB", "Sgpt", "Sgot", "Alkphos", "ALB",
                            "Status_Label"]].copy()
for c in ["TB", "Sgpt", "Sgot", "Alkphos"]:
    pair_plot_df[c] = np.log10(pair_plot_df[c])
pair_plot_df = pair_plot_df.rename(columns={c: f"log10 {c}" for c in
                                            ["TB", "Sgpt", "Sgot", "Alkphos"]})
g = sns.pairplot(pair_plot_df, hue="Status_Label", hue_order=STATUS_ORDER,
                 palette=STATUS_PALETTE, corner=True, diag_kind="kde",
                 plot_kws={"s": 10, "alpha": 0.5, "linewidth": 0})
g.fig.suptitle("Pair plot of key liver markers (stratified sample, n = "
               f"{len(pair_plot_df):,})", y=1.02, fontweight="bold")
g.savefig(FIG_DIR / "13b_pairplot.png", bbox_inches="tight")
plt.show()
plt.close(g.fig)

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Interpretation:
# * Three tight clusters of related tests stand out, and they match
#   physiology:
#     - TB and DB (rho = 0.96): direct bilirubin is part of total
#       bilirubin, so they carry almost the same information.
#     - SGPT and SGOT (rho = 0.77): both are liver-cell injury enzymes.
#     - ALB with TP (0.77) and with A/G ratio (0.75): albumin is the main
#       component of total protein and the numerator of the A/G ratio.
# * Implication: these clusters create multicollinearity. Logistic
#   Regression coefficients for correlated pairs can share or even swap
#   credit, so individual coefficients must be interpreted as a group
#   (CELL 25), and engineered features should not simply re-add the same
#   information.
# * Correlations with the target are modest (|rho| at most 0.32), led by
#   SGOT, TB, DB, SGPT and Alkphos (positive, 0.27-0.32) and A/G ratio and
#   albumin (negative, about -0.17 to -0.19).
#   Age and total protein have near-zero correlation with the target.
# * The pair plot shows the two classes overlapping heavily in every
#   2-D view; liver patients spread into the high-bilirubin / high-enzyme
#   corner, whereas non-liver patients cluster near normal values. This
#   suggests a model will identify the clearly abnormal cases well and
#   struggle with near-normal liver patients.

# =============================================================================
# CELL 14: OUTLIER ANALYSIS
# =============================================================================
"""
OUTLIER ANALYSIS  (Rubric T3.3)
-------------------------------
IQR rule: a value is an outlier if it lies below Q1 - 1.5*IQR or above
Q3 + 1.5*IQR. We apply it on the raw scale (as required) and again on the
log scale, because the IQR rule assumes a roughly symmetric distribution and
over-flags right-skewed lab values.
"""


def iqr_outliers(series):
    s = series.dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return ((series < lo) | (series > hi)) & series.notna(), lo, hi


out_rows = []
for col in NUM_COLS:
    mask_raw, lo, hi = iqr_outliers(eda[col])
    if col in SKEWED:
        mask_log, _, _ = iqr_outliers(np.log1p(eda[col]))
    else:
        mask_log = mask_raw
    out_rows.append({
        "Feature": col,
        "Lower fence": round(lo, 2),
        "Upper fence": round(hi, 2),
        "Outliers (raw IQR)": int(mask_raw.sum()),
        "% outliers (raw)": round(mask_raw.mean() * 100, 2),
        "Outliers (log IQR)": int(mask_log.sum()),
        "% outliers (log)": round(mask_log.mean() * 100, 2),
        "% of outliers that are liver patients":
            round(eda.loc[mask_raw, "Target"].mean() * 100, 1) if mask_raw.any()
            else np.nan,
    })
outlier_report = pd.DataFrame(out_rows)
any_outlier = np.zeros(len(eda), dtype=bool)
for col in LAB_COLS:
    any_outlier |= iqr_outliers(eda[col])[0].values

banner("IQR OUTLIER REPORT")
print(outlier_report.to_string(index=False))
print(f"\nRows with >= 1 raw-scale lab outlier: {any_outlier.sum():,} "
      f"({any_outlier.mean():.1%})")
print(f"Liver-patient share among those rows: "
      f"{eda.loc[any_outlier, 'Target'].mean():.1%}  vs  "
      f"{eda.loc[~any_outlier, 'Target'].mean():.1%} in rows without outliers")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
melt_raw = eda[LAB_COLS].melt(var_name="Feature", value_name="Value").dropna()
sns.boxplot(data=melt_raw, x="Feature", y="Value", color=CLR_POS, fliersize=1.5,
            width=0.5, ax=axes[0])
axes[0].set_yscale("log")
axes[0].set_title("All lab values - raw scale (log axis)")
melt_std = ((log_frame[LAB_COLS] - log_frame[LAB_COLS].median()) /
            (log_frame[LAB_COLS].quantile(.75) - log_frame[LAB_COLS].quantile(.25))
            ).melt(var_name="Feature", value_name="Robust z").dropna()
sns.boxplot(data=melt_std, x="Feature", y="Robust z", color=CLR_NEG, fliersize=1.5,
            width=0.5, ax=axes[1])
axes[1].set_title("After log1p (skewed labs) + robust scaling")
show_and_save(fig, "14_outliers")

log_decision("Outliers", "Kept all outliers; applied log1p to TB, DB, Alkphos, "
             "Sgpt, Sgot and engineered ratios inside the pipeline",
             "Extreme values are clinically possible and strongly linked to "
             "the outcome; removing them would delete the sickest patients",
             "Reduces leverage of extremes without deleting information")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Report and decision:
# * On the raw scale the IQR rule flags 11-14% of values for each enzyme and
#   bilirubin measure, and 31.2% of all rows have at least one flagged lab
#   value. After a log transform the flags roughly halve (4-9%), which
#   confirms that most "outliers" are simply the long right tail of a skewed
#   distribution, not errors.
# * Business impact: 92.3% of rows with an outlier are liver patients,
#   against 61.9% of rows without one (base rate 71%). Outliers ARE the
#   signal - they are the patients with markedly abnormal results.
# * Decision: KEEP all outliers. Removing them would systematically delete
#   the sickest patients, bias the model towards mild cases and make it
#   worse at exactly the cases where it matters most. Instead, we reduce
#   their mathematical leverage with a log transform and standard scaling
#   inside the pipeline. Protein measures (TP, ALB, A/G) have few outliers
#   and are left on their natural scale.

# =============================================================================
# CELL 15: FEATURE ENGINEERING
# =============================================================================
"""
FEATURE ENGINEERING  (Rubric T4.2)
----------------------------------
Each feature is computed row-by-row from that patient's own values, so it
uses no information from other rows and can be created before the split
without leakage. Missing inputs give a missing output, which the pipeline
imputes later.

| Feature              | Formula                    | Rationale                        |
|----------------------|----------------------------|----------------------------------|
| Age_Group            | bins <18,18-29,30-44,45-59,60+ | Readable cohorts for EDA and |
|                      |                            | fairness checks                  |
| DB_TB_Ratio          | DB / TB                    | Share of bilirubin that is       |
|                      |                            | conjugated; pattern indicator    |
| AST_ALT_Ratio        | Sgot / Sgpt                | "De Ritis ratio", widely used to |
|                      |                            | describe liver-injury patterns   |
| Globulin             | TP - ALB                   | Estimated globulin; protein      |
|                      |                            | balance                          |
| Indirect_Bilirubin   | TB - DB                    | Unconjugated fraction            |
| Abnormal_LFT_Count   | # of TB>1.2, DB>0.3,       | Simple "how many tests are       |
|                      | Alkphos>147, Sgpt>56,      | abnormal" burden score           |
|                      | Sgot>40, ALB<3.5           |                                  |

Reference limits used for Abnormal_LFT_Count are commonly quoted adult
upper/lower limits; they vary by laboratory and are an assumption for
analytical purposes only.
"""

fe = clean.copy()
fe["Age_Group"] = pd.cut(fe["Age"], bins=AGE_BINS, labels=AGE_LABELS)
fe["DB_TB_Ratio"] = fe["DB"] / fe["TB"]
fe["AST_ALT_Ratio"] = fe["Sgot"] / fe["Sgpt"]
fe["Globulin"] = fe["TP"] - fe["ALB"]
fe["Indirect_Bilirubin"] = fe["TB"] - fe["DB"]

REF_LIMITS = {"TB": (">", 1.2), "DB": (">", 0.3), "Alkphos": (">", 147),
              "Sgpt": (">", 56), "Sgot": (">", 40), "ALB": ("<", 3.5)}
flags = pd.DataFrame({
    c: (fe[c] > v) if op == ">" else (fe[c] < v) for c, (op, v) in REF_LIMITS.items()
})
fe["Abnormal_LFT_Count"] = flags.sum(axis=1)

ENGINEERED = ["DB_TB_Ratio", "AST_ALT_Ratio", "Globulin", "Indirect_Bilirubin",
              "Abnormal_LFT_Count"]
eng_summary = []
for col in ENGINEERED:
    a = fe.loc[fe.Target == 1, col].dropna()
    b = fe.loc[fe.Target == 0, col].dropna()
    u = stats.mannwhitneyu(a, b).statistic / (len(a) * len(b))
    eng_summary.append({
        "Feature": col, "Median (Liver)": a.median(),
        "Median (Non-liver)": b.median(),
        "Single-feature AUC": max(u, 1 - u),
        "Missing": int(fe[col].isna().sum()),
        "Max |Spearman| with an input": max(
            abs(fe[[col, src]].corr(method="spearman").iloc[0, 1])
            for src in {"DB_TB_Ratio": ["DB", "TB"],
                        "AST_ALT_Ratio": ["Sgot", "Sgpt"],
                        "Globulin": ["TP", "ALB"],
                        "Indirect_Bilirubin": ["TB", "DB"],
                        "Abnormal_LFT_Count": ["TB", "Sgot"]}[col]),
    })
eng_summary = pd.DataFrame(eng_summary)
banner("ENGINEERED FEATURE SUMMARY")
print(eng_summary.round(3).to_string(index=False))

burden = fe.groupby("Abnormal_LFT_Count")["Target"].agg(["count", "mean"])
burden.columns = ["Patients", "Liver-patient share"]
print("\nLiver-patient share by number of abnormal LFTs:")
print(burden.assign(**{"Liver-patient share": lambda d:
                       (d["Liver-patient share"] * 100).round(1)}).to_string())

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, col in zip(axes[:2], ["DB_TB_Ratio", "AST_ALT_Ratio"]):
    sns.kdeplot(data=fe, x=col, hue="Status_Label", hue_order=STATUS_ORDER,
                palette=STATUS_PALETTE, common_norm=False, linewidth=2,
                log_scale=(col == "AST_ALT_Ratio"), ax=ax)
    ax.set_title(f"{col} by status")
axes[2].bar(burden.index.astype(str), burden["Liver-patient share"] * 100,
            color=CLR_POS, width=0.6)
for i, v in enumerate(burden["Liver-patient share"] * 100):
    axes[2].text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
axes[2].set_ylim(0, 105)
axes[2].set_xlabel("Number of abnormal LFTs")
axes[2].set_ylabel("% liver patients")
axes[2].set_title("Liver-patient share by abnormal-test count")
show_and_save(fig, "15_engineered_features")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# For every feature: formula -> business rationale -> benefit
# * Age_Group (binned Age): readable cohorts for reporting and subgroup
#   fairness checks. Benefit: lets us check whether the model performs
#   equally across ages. Used for analysis, not as a model input (Age is
#   already in the model as a continuous value).
# * DB_TB_Ratio = DB / TB: shows what fraction of bilirubin has been
#   processed by the liver. Benefit: a pattern feature that is independent
#   of the absolute bilirubin level; higher in liver patients.
# * AST_ALT_Ratio = Sgot / Sgpt: the De Ritis ratio, commonly used to
#   describe the pattern of liver-cell injury. Benefit: adds the *balance*
#   between two enzymes, which the raw values do not express directly.
# * Globulin = TP - ALB: estimated globulin, the non-albumin protein.
#   Benefit: separates the two components of total protein.
# * Indirect_Bilirubin = TB - DB: unconjugated fraction. Created for
#   completeness but EXCLUDED from the model because it is an exact linear
#   combination of TB and DB (perfect redundancy).
# * Abnormal_LFT_Count: number of tests outside common reference limits.
#   The liver-patient share rises from 42% with no abnormal tests to 93%
#   with all six abnormal (1 and 2 abnormal tests are similar at ~53-54%),
#   an intuitive story for stakeholders. EXCLUDED from the baseline model
#   because it is a hand-thresholded summary of inputs already present and
#   depends on lab-specific reference limits; kept for EDA and reporting.
# Redundancy: Globulin together with ALB and TP, and the A/G ratio, are
# mathematically linked. Logistic Regression with L2 regularisation copes
# with this, but coefficients in that group must be read together.

# =============================================================================
# CELL 16: FEATURE SELECTION
# =============================================================================
"""
FEATURE SELECTION  (Rubric T4.1)
--------------------------------
Selection was decided on domain logic and leakage review, then the value of
the engineered features was checked with cross-validation on the TRAINING set
only (CELL 18), never on the test set.
"""

NUMERIC_FEATURES = ["Age", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB",
                    "AG_Ratio", "DB_TB_Ratio", "AST_ALT_Ratio", "Globulin"]
LOG_FEATURES = ["TB", "DB", "Alkphos", "Sgpt", "Sgot", "DB_TB_Ratio",
                "AST_ALT_Ratio"]
LINEAR_FEATURES = [c for c in NUMERIC_FEATURES if c not in LOG_FEATURES]
CATEGORICAL_FEATURES = ["Gender"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Geography check: does the outcome rate vary by city / state at all?
geo_rates = {
    level: fe.groupby(col)["Target"].mean()
    for level, col in [("City", "City_Name"), ("State", "State_Name")]
}
geo_chi = {
    level: stats.chi2_contingency(pd.crosstab(fe[col], fe["Target"]))[1]
    for level, col in [("City", "City_Name"), ("State", "State_Name")]
}
banner("GEOGRAPHY: IS THERE ANY SIGNAL?")
for level, rates in geo_rates.items():
    print(f"{level}: liver-patient share ranges {rates.min():.1%} - "
          f"{rates.max():.1%} across {len(rates)} groups "
          f"(chi-square p = {geo_chi[level]:.3f})")

selection_table = pd.DataFrame([
    ["ID", "Excluded", "Identifier; no clinical meaning; privacy; would let "
     "the model memorise row order"],
    ["Status / Status_Label", "Excluded", "Target itself - direct leakage"],
    ["City_Code / City_Name", "Excluded", "Outcome share is flat across cities; "
     "risk of geographic bias; no clinical rationale"],
    ["State_Code / State_Name", "Excluded", "Same as city; only 18 of 36 states "
     "present, so it would not generalise"],
    ["AG_Inconsistent_Flag", "Excluded", "Data-quality flag, not a patient "
     "property; could encode lab-process artefacts"],
    ["Indirect_Bilirubin", "Excluded", "Exact linear combination TB - DB"],
    ["Abnormal_LFT_Count", "Excluded (EDA only)", "Hand-thresholded; lab-specific "
     "reference limits"],
    ["Age_Group", "Excluded (fairness reporting)", "Redundant with continuous Age"],
    ["Age", "Selected", "Demographic context; weak alone but may interact"],
    ["Gender", "Selected", "Demographic context; checked for fairness"],
    ["TB, DB", "Selected", "Strongest single markers (bilirubin clearance)"],
    ["Alkphos", "Selected", "Bile-flow (cholestatic) marker"],
    ["Sgpt, Sgot", "Selected", "Liver-cell injury markers"],
    ["TP, ALB, AG_Ratio", "Selected", "Synthetic function / protein balance"],
    ["DB_TB_Ratio, AST_ALT_Ratio, Globulin", "Selected", "Pattern features that "
     "add relationships between tests"],
], columns=["Feature", "Decision", "Reason"])
banner("FEATURE SELECTION DECISIONS")
print(selection_table.to_string(index=False))

log_decision("Feature selection", "Excluded ID, City, State and data-quality "
             "flags from model features",
             "No clinical rationale; flat outcome rate by geography; fairness "
             "and privacy risk", f"{len(MODEL_FEATURES)} model features")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# * Data leakage: the only direct leakage risk (Status) is excluded. ID is
#   excluded because identifiers can accidentally encode order or source.
#   All learned preprocessing happens inside the pipeline (CELL 18). A subtler
#   leakage risk - the same clinical profile appearing in both train and test
#   - is measured in CELL 21.
# * Business relevance: every selected feature is a routinely available
#   demographic or standard LFT value, so the model could, in principle, run
#   on data a hospital already collects.
# * Geography: the liver-patient share is almost identical in every city and
#   state (within a few percentage points, chi-square not significant). That
#   pattern suggests codes were assigned independently of the outcome, so
#   geography carries no predictive information here. Including it would
#   add 29-47 dummy variables of noise and create a channel for geographic
#   bias. It is excluded.
# * Predictive importance: bilirubin, enzymes and albumin carry the signal
#   (CELL 12). Age, Gender and TP are weak alone but cheap and retained for
#   completeness and fairness auditing.

# =============================================================================
# CELL 17: TRAIN TEST SPLIT
# =============================================================================
"""
TRAIN / TEST SPLIT  (Rubric T4.3)
---------------------------------
* 80 / 20 split, stratified on Target, random_state = 42.
* The test set is set aside now and is touched exactly once, in CELL 21.
  All modelling choices (features, threshold policy) use the training set or
  cross-validation within it.

Why stratify? With a 71/29 class mix, a random split could by chance put a
slightly different class balance in the test set. Stratification guarantees
both sets have the same mix, so test metrics are comparable to training
metrics and to future milestones that reuse this split.
"""

X = fe[MODEL_FEATURES].copy()
y = fe["Target"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)

split_report = pd.DataFrame({
    "Rows": [len(X_train), len(X_test)],
    "Share of data": [len(X_train) / len(X), len(X_test) / len(X)],
    "Liver patients": [int(y_train.sum()), int(y_test.sum())],
    "Non-liver patients": [int((1 - y_train).sum()), int((1 - y_test).sum())],
    "% Liver": [y_train.mean() * 100, y_test.mean() * 100],
}, index=["Train", "Test"])
banner("STRATIFIED SPLIT")
print(split_report.round(2).to_string())
print(f"Features: {X.shape[1]}  ->  {MODEL_FEATURES}")

# Save the split indices so Milestones 2-4 can reuse the exact same test set
split_ids = pd.DataFrame({
    "ID": fe.loc[X_train.index, "ID"].tolist() + fe.loc[X_test.index, "ID"].tolist(),
    "Split": ["train"] * len(X_train) + ["test"] * len(X_test),
})
log_decision("Split", "80/20 stratified split, random_state=42; split IDs "
             "exported", "Reproducible, comparable held-out set for all "
             "milestones", f"Train {len(X_train):,} / Test {len(X_test):,}")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The split produced 24,060 training and 6,015 test records with an
# identical 71.4% liver-patient share in each. The exact train/test IDs are
# exported (CELL 32) so that Milestones 2 and 3 can compare models on the
# same untouched test records, as the brief requires.

# =============================================================================
# CELL 18: PREPROCESSING PIPELINE
# =============================================================================
"""
PREPROCESSING PIPELINE  (Rubric T3.2, T3.4, T4.4)
-------------------------------------------------
Pipeline + ColumnTransformer guarantee that every learned parameter (medians,
modes, means, standard deviations, category lists) is fitted on the training
rows only, and re-applied unchanged to test rows and future patients.

NUMERIC PIPELINE - skewed labs and ratios (TB, DB, Alkphos, Sgpt, Sgot,
                   DB_TB_Ratio, AST_ALT_Ratio)
  1. SimpleImputer(strategy="median")  - median is robust to the extreme tail;
     a mean would be dragged upward by a few very high values.
  2. FunctionTransformer(np.log1p)     - compresses the long right tail so
     extreme patients do not dominate the linear model.
  3. StandardScaler()                  - puts every feature on the same scale
     (mean 0, SD 1) so L2 regularisation treats them fairly and coefficients
     are comparable "per 1 SD".

NUMERIC PIPELINE - approximately symmetric (Age, TP, ALB, AG_Ratio, Globulin)
  1. SimpleImputer(strategy="median")
  2. StandardScaler()

CATEGORICAL PIPELINE (Gender)
  1. SimpleImputer(strategy="most_frequent") - mode imputation (Male) for the
     ~3% missing. Alternative considered: an explicit "Unknown" category.
     The outcome rate for missing gender matches the rest (CELL 11), so mode
     imputation does not distort the signal.
  2. OneHotEncoder(handle_unknown="ignore") - converts the label to 0/1
     columns; unknown future labels are ignored instead of crashing.
"""

skewed_pipeline = Pipeline([
    ("impute_median", SimpleImputer(strategy="median")),
    ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ("scale", StandardScaler()),
])
linear_pipeline = Pipeline([
    ("impute_median", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
categorical_pipeline = Pipeline([
    ("impute_mode", SimpleImputer(strategy="most_frequent")),
    ("one_hot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num_log", skewed_pipeline, LOG_FEATURES),
        ("num", linear_pipeline, LINEAR_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ],
    remainder="drop",
    verbose_feature_names_out=False,
)

# Inspect what the pipeline does (fitted on TRAIN only)
X_train_t = pd.DataFrame(
    preprocessor.fit_transform(X_train).astype(float),
    columns=preprocessor.get_feature_names_out(), index=X_train.index,
)
banner("PREPROCESSING CHECK (training data after transformation)")
print(f"Input columns : {X_train.shape[1]}  ->  Output columns: {X_train_t.shape[1]}")
print(f"Output columns: {list(X_train_t.columns)}")
print(f"Missing values after transform: {int(X_train_t.isna().sum().sum())}")
print("\nMeans (should be ~0) and SDs (should be ~1) of numeric outputs:")
print(X_train_t[[c for c in X_train_t.columns if not c.startswith("Gender")]]
      .agg(["mean", "std"]).T.round(3).to_string())
print("\nImputation values learned from TRAIN:")
learned = {
    **dict(zip(LOG_FEATURES,
               preprocessor.named_transformers_["num_log"]
               .named_steps["impute_median"].statistics_)),
    **dict(zip(LINEAR_FEATURES,
               preprocessor.named_transformers_["num"]
               .named_steps["impute_median"].statistics_)),
    "Gender": preprocessor.named_transformers_["cat"]
    .named_steps["impute_mode"].statistics_[0],
}
print(pd.Series(learned).to_string())

# Training-only check: do engineered features help? (5-fold stratified CV)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
base_features = ["Age", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB",
                 "AG_Ratio", "Gender"]


def make_preprocessor(features):
    num = [f for f in features if f not in CATEGORICAL_FEATURES]
    return ColumnTransformer([
        ("num_log", skewed_pipeline, [f for f in num if f in LOG_FEATURES]),
        ("num", linear_pipeline, [f for f in num if f not in LOG_FEATURES]),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ], verbose_feature_names_out=False)


fs_rows = []
for label, feats in [("Raw clinical features only", base_features),
                     ("Raw + engineered (selected)", MODEL_FEATURES)]:
    p = Pipeline([("prep", make_preprocessor(feats)),
                  ("model", LogisticRegression(class_weight="balanced",
                                               max_iter=2000,
                                               random_state=RANDOM_STATE))])
    s = cross_validate(p, X_train[feats], y_train, cv=cv,
                       scoring=["roc_auc", "average_precision", "recall",
                                "balanced_accuracy"])
    fs_rows.append({"Feature set": label, "n features": len(feats),
                    "CV ROC-AUC": s["test_roc_auc"].mean(),
                    "CV PR-AUC": s["test_average_precision"].mean(),
                    "CV Recall": s["test_recall"].mean(),
                    "CV Balanced Acc": s["test_balanced_accuracy"].mean()})
fs_compare = pd.DataFrame(fs_rows)
banner("FEATURE-SET COMPARISON (5-fold CV on TRAINING data only)")
print(fs_compare.round(4).to_string(index=False))

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# * The pipeline turns 13 input columns into 14 model-ready columns
#   (12 scaled numeric + 2 one-hot Gender columns) with zero missing values.
# * Because imputation and scaling live inside the Pipeline, cross-validation
#   and the final test evaluation are leakage-safe: test rows never influence
#   a median, mean or SD.
# * The training-only CV comparison above shows whether engineered features
#   add value. They do not, in practice: CV ROC-AUC moves from 0.758 to
#   0.759 and recall is unchanged within noise. Ratios of existing inputs
#   mostly re-express information the model already sees. We keep them
#   because they are clinically interpretable, cost nothing in performance,
#   and may matter more to the non-linear models of Milestone 2.
# * The same fitted pipeline object can be saved and reused for scoring new
#   records in later milestones.

# =============================================================================
# CELL 19: LOGISTIC REGRESSION THEORY
# =============================================================================
"""
LOGISTIC REGRESSION - BUSINESS-FRIENDLY EXPLANATION
===================================================

What it is
----------
Logistic Regression estimates the probability that a record belongs to the
positive class (here: "liver patient"). It adds up each feature multiplied
by a weight (a "log-odds score") and passes the total through an S-shaped
curve that turns any number into a probability between 0 and 1:

        P(liver patient) = 1 / (1 + exp(-(b0 + b1*x1 + b2*x2 + ...)))

A threshold (0.5 by default) converts the probability into a yes/no label.

Plain-English analogy: a scorecard. Each test result adds or subtracts
points; the total points are converted into a probability.

Why it is chosen as the baseline
--------------------------------
* Transparent: each weight shows the direction and strength of a feature's
  association with the outcome, which clinicians and reviewers can inspect.
* Calibrated-ish probabilities out of the box, useful for risk ranking.
* Fast, stable, and well understood - the standard benchmark that any more
  complex model in Milestones 2-3 must beat to justify its extra complexity.

Advantages
----------
* Interpretable coefficients and odds ratios.
* Low risk of over-fitting with regularisation (L2, C = 1.0 here).
* Handles class imbalance via class weights.
* Easy to audit, explain and deploy.

Limitations
-----------
* Assumes a linear relationship between features and log-odds; misses
  thresholds and interactions unless they are engineered.
* Sensitive to correlated inputs (TB/DB, Sgpt/Sgot): coefficients can share
  or swap credit, so they must be interpreted as groups.
* Sensitive to extreme values - addressed here with log transforms.
* A coefficient shows association in THIS dataset, not a cause.
"""

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Logistic Regression is the right first model: it is the most explainable
# option, it creates a fair benchmark for later milestones, and its
# limitations (linearity, collinearity) are known and partly mitigated by
# the preprocessing choices above.

# =============================================================================
# CELL 20: MODEL TRAINING
# =============================================================================
"""
MODEL TRAINING  (Rubric T4.4)
-----------------------------
* Estimator: LogisticRegression(class_weight="balanced", C=1.0, L2 penalty,
  solver="lbfgs", max_iter=2000, random_state=42)
* class_weight="balanced": the minority class (non-liver) is up-weighted in
  the loss so the model does not simply learn to predict the majority. This
  is applied INSIDE training only; the test set keeps its natural mix.
* The full Pipeline (preprocessing + model) is fitted on X_train only.
* 5-fold stratified cross-validation on the training set measures stability
  before the test set is opened.
"""

baseline_model = Pipeline([
    ("preprocess", preprocessor),
    ("model", LogisticRegression(class_weight="balanced", C=1.0, solver="lbfgs",
                                 max_iter=2000, random_state=RANDOM_STATE)),
])

cv_scores = cross_validate(
    baseline_model, X_train, y_train, cv=cv,
    scoring={"Accuracy": "accuracy", "Precision": "precision",
             "Recall": "recall", "F1": "f1", "ROC_AUC": "roc_auc",
             "PR_AUC": "average_precision",
             "Balanced_Accuracy": "balanced_accuracy"},
    return_train_score=True,
)
cv_table = pd.DataFrame({
    m: {"CV mean": cv_scores[f"test_{m}"].mean(),
        "CV std": cv_scores[f"test_{m}"].std(),
        "Train mean": cv_scores[f"train_{m}"].mean()}
    for m in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC",
              "Balanced_Accuracy"]
}).T

baseline_model.fit(X_train, y_train)

banner("MODEL TRAINING COMPLETED")
lr = baseline_model.named_steps["model"]
params = {k: v for k, v in lr.get_params().items()
          if k in ["C", "class_weight", "max_iter", "solver",
                   "random_state", "fit_intercept", "tol"]}
params["regularisation"] = "L2 (scikit-learn default)"
print("Logistic Regression parameters:")
for k, v in params.items():
    print(f"  {k:<14}: {v}")
print(f"  {'intercept':<14}: {lr.intercept_[0]:.4f}")
print(f"  {'n_features_in':<14}: {lr.n_features_in_}")
print(f"  {'iterations':<14}: {int(lr.n_iter_[0])}")
print("\n5-fold stratified cross-validation on TRAINING data:")
print(cv_table.round(4).to_string())

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# * The model converged well within the iteration limit.
# * Cross-validated scores vary very little between folds (small standard
#   deviations), so performance is stable rather than lucky.
# * Training and validation scores are almost identical, so there is no
#   sign of over-fitting. This is expected for a regularised linear model
#   and indicates that the limiting factor is the model's flexibility, not
#   variance. More flexible models (Milestone 2) are the logical next step.

# =============================================================================
# CELL 21: MODEL EVALUATION
# =============================================================================
"""
MODEL EVALUATION  (Rubric T4.5, T5.3)
-------------------------------------
Positive class = Liver Patient (Target = 1). Default threshold = 0.50.

Threshold assumption: 0.50 is a convention, not a clinical choice. Because
missing a liver patient is usually costlier than an extra follow-up, we also
report an ALTERNATIVE threshold chosen on TRAINING out-of-fold predictions to
reach at least 85% sensitivity. The test set is not used to choose it.
"""

# ---- Threshold policy from training out-of-fold predictions -----------------
oof_proba = cross_val_predict(baseline_model, X_train, y_train, cv=cv,
                              method="predict_proba")[:, 1]
TARGET_SENSITIVITY = 0.85
fpr_tr, tpr_tr, thr_tr = roc_curve(y_train, oof_proba)
idx = np.argmax(tpr_tr >= TARGET_SENSITIVITY)
SENSITIVE_THRESHOLD = float(thr_tr[idx])
log_decision("Threshold", f"Primary threshold 0.50; secondary threshold "
             f"{SENSITIVE_THRESHOLD:.3f} chosen on TRAIN out-of-fold "
             f"predictions for >= {TARGET_SENSITIVITY:.0%} sensitivity",
             "Missed liver patients are the costlier error; test set kept "
             "untouched", "Both reported")

# ---- The one and only use of the test set ----------------------------------
test_proba = baseline_model.predict_proba(X_test)[:, 1]


def metric_set(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, pred),
        "Precision (PPV)": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "Negative Predictive Value": tn / (tn + fn) if (tn + fn) else np.nan,
        "F1 Score": f1_score(y_true, pred),
        "ROC AUC": roc_auc_score(y_true, proba),
        "PR AUC (Average Precision)": average_precision_score(y_true, proba),
        "Log Loss": log_loss(y_true, proba),
        "Brier Score": brier_score_loss(y_true, proba),
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    }


m_default = metric_set(y_test, test_proba, 0.5)
m_sensitive = metric_set(y_test, test_proba, SENSITIVE_THRESHOLD)
majority = metric_set(y_test, np.ones(len(y_test)) * 0.999, 0.5)
majority.update({"ROC AUC": 0.5, "PR AUC (Average Precision)": y_test.mean(),
                 "Log Loss": np.nan, "Brier Score": np.nan})

metrics_table = pd.DataFrame({
    "Baseline LR @ 0.50": m_default,
    f"Baseline LR @ {SENSITIVE_THRESHOLD:.3f} (sensitivity policy)": m_sensitive,
    "Reference: always 'liver'": majority,
})
banner("TEST-SET METRICS (positive class = Liver Patient)")
print(metrics_table.apply(lambda col: col.map(
    lambda v: f"{v:,.0f}" if float(v).is_integer() and v > 1 else f"{v:,.4f}"
)).to_string())

# ---- Clinical-profile overlap diagnostic (leakage-style risk) --------------
profile_cols = ["Age", "Gender", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP",
                "ALB", "AG_Ratio"]
train_hash = set(pd.util.hash_pandas_object(fe.loc[X_train.index, profile_cols],
                                            index=False))
test_hash = pd.util.hash_pandas_object(fe.loc[X_test.index, profile_cols],
                                       index=False)
seen_mask = test_hash.isin(train_hash).values
overlap_rate = seen_mask.mean()
unseen_auc = roc_auc_score(y_test[~seen_mask], test_proba[~seen_mask])
seen_auc = roc_auc_score(y_test[seen_mask], test_proba[seen_mask])
banner("TRAIN/TEST CLINICAL-PROFILE OVERLAP")
print(f"Test records whose exact clinical profile also appears in TRAIN: "
      f"{seen_mask.sum():,} / {len(seen_mask):,} ({overlap_rate:.1%})")
print(f"ROC-AUC on test records with a twin in train : {seen_auc:.4f}")
print(f"ROC-AUC on test records with NO twin in train: {unseen_auc:.4f}")
log_decision("Evaluation", "Measured train/test clinical-profile overlap and "
             "reported AUC on 'unseen' profiles", "Replicated profiles can "
             "inflate test metrics", f"{overlap_rate:.1%} of test rows have a "
             "twin in train")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Metric-by-metric interpretation (default 0.50 threshold; values printed
# above):
# * Accuracy (0.649) - LOWER than the 71% "always say liver" reference. This
#   is expected and intended: class weighting trades some majority-class
#   hits for much better detection of non-liver patients. It is the clearest
#   illustration of why accuracy alone misleads on imbalanced data.
# * Precision (0.886) - when the model says "liver patient", it is right
#   about 89% of the time (compared with a 71% base rate).
# * Recall / Sensitivity (0.584) - the model finds only 58% of liver
#   patients at 0.50: 1,788 of 4,293 test liver patients (about 4 in 10)
#   would be missed. This is the most important weakness of the baseline.
# * Specificity (0.812) - 81% of non-liver patients are correctly cleared.
# * F1 (0.704) - balances precision and recall; held back by recall.
# * ROC-AUC (0.761) - if we pick one liver and one non-liver patient at
#   random, the model ranks the liver patient higher about 76% of the time.
#   Fair discrimination for a baseline; well below what a deployable tool
#   would need.
# * PR-AUC (0.897) - must be compared with the 0.714 floor of a random model
#   (because liver patients are the majority). It is a clear but not
#   dramatic improvement.
# * Log loss (0.576) / Brier (0.203) - recorded as reference points for the
#   calibration work in Milestone 2.
# * Sensitivity policy: the 0.318 threshold (chosen on training data only)
#   raises sensitivity to 85.1% but specificity falls to 39.7% - false
#   positives more than triple (323 -> 1,038). This is the core trade-off
#   the business must own (CELL 24).
# * Training CV (ROC-AUC 0.759) and test (0.761) agree closely, so the test
#   result is not a lucky draw.
# * Overlap risk: 52.3% of test records have an identical clinical twin in
#   training because of replicated profiles in the source data. For this
#   low-capacity linear model the effect is negligible (AUC 0.763 on twins
#   vs 0.759 on unseen profiles). Flexible models in Milestone 2 (deep
#   trees, boosting) CAN memorise twins, so Milestone 2 must report the
#   unseen-profile AUC or use group-aware splitting.
# This is an analytical baseline, not a diagnostic test. A probability from
# this model is not a diagnosis and must not drive treatment decisions.

# =============================================================================
# CELL 22: CONFUSION MATRIX
# =============================================================================
"""
CONFUSION MATRIX  (Rubric T4.5)
-------------------------------
Rows = actual class, columns = predicted class, positive = Liver Patient.
"""

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, thr, ttl in [(axes[0], 0.5, "Threshold 0.50"),
                     (axes[1], SENSITIVE_THRESHOLD,
                      f"Threshold {SENSITIVE_THRESHOLD:.3f} (sensitivity policy)")]:
    pred = (test_proba >= thr).astype(int)
    cm = confusion_matrix(y_test, pred, labels=[1, 0])
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    annot = np.array([[f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}% of row)"
                       for j in range(2)] for i in range(2)])
    names = np.array([["TP", "FN"], ["FP", "TN"]])
    annot = np.char.add(np.char.add(names, "\n"), annot)
    sns.heatmap(cm_pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100,
                cbar=False, linewidths=2, linecolor="white",
                xticklabels=["Pred: Liver", "Pred: Non-liver"],
                yticklabels=["Actual: Liver", "Actual: Non-liver"], ax=ax)
    ax.set_title(ttl)
show_and_save(fig, "22_confusion_matrix")

banner("CONFUSION MATRIX COUNTS (test set)")
cm_summary = pd.DataFrame({
    "@0.50": [m_default[k] for k in ["TP", "FN", "FP", "TN"]],
    f"@{SENSITIVE_THRESHOLD:.3f}": [m_sensitive[k] for k in ["TP", "FN", "FP", "TN"]],
}, index=["True Positive", "False Negative", "False Positive", "True Negative"])
print(cm_summary.to_string())

# Error profile: how do missed liver patients look?
err = fe.loc[X_test.index, ["Age", "Gender"] + LAB_COLS].copy()
err["Actual"] = y_test.values
err["Pred"] = (test_proba >= 0.5).astype(int)
err["Group"] = np.select(
    [(err.Actual == 1) & (err.Pred == 1), (err.Actual == 1) & (err.Pred == 0),
     (err.Actual == 0) & (err.Pred == 1), (err.Actual == 0) & (err.Pred == 0)],
    ["TP", "FN", "FP", "TN"], default="NA")
fn_profile = err.groupby("Group")[["TB", "DB", "Sgpt", "Sgot", "Alkphos", "ALB"]]\
    .median().reindex(["TP", "FN", "FP", "TN"])
print("\nMedian lab values by outcome group (@0.50):")
print(fn_profile.round(2).to_string())

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# * True Positive: liver patient correctly flagged - the useful catches.
# * True Negative: non-liver patient correctly cleared.
# * False Positive: non-liver patient flagged. Cost: extra review, possible
#   further tests and patient anxiety. Usually recoverable.
# * False Negative: liver patient NOT flagged. Cost: a missed opportunity for
#   earlier follow-up. In decision-support terms this is the more serious
#   error, which is why we analyse it carefully.
# * The error-profile table shows that missed liver patients (FN) have lab
#   values that look like non-liver patients - near-normal bilirubin and
#   enzymes. The model does well on clearly abnormal results and struggles
#   with liver patients whose standard tests are near-normal. That is a
#   limitation of the available features as much as the model; it means a
#   "negative" output must never be read as reassurance.
# * Implication: any operational use would need human review of all
#   outputs and should never use a negative prediction to rule out disease.

# =============================================================================
# CELL 23: ROC CURVE
# =============================================================================
"""
ROC CURVE  (Rubric T4.5)
------------------------
The ROC curve plots sensitivity (true-positive rate) against 1 - specificity
(false-positive rate) for every possible threshold.
"""

fpr, tpr, thr = roc_curve(y_test, test_proba)
roc_auc = roc_auc_score(y_test, test_proba)

fig, ax = plt.subplots(figsize=(6.5, 6))
ax.plot(fpr, tpr, color=CLR_POS, lw=2, label=f"Baseline LR (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], color=CLR_NEUTRAL, lw=1.2, ls="--",
        label="No-skill (AUC = 0.500)")
for t, mk in [(0.5, "o"), (SENSITIVE_THRESHOLD, "s")]:
    p = (test_proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, p, labels=[0, 1]).ravel()
    ax.scatter(fp / (fp + tn), tp / (tp + fn), s=70, marker=mk, color="#191919",
               zorder=5, label=f"Threshold {t:.3f}")
ax.set_xlabel("False positive rate (1 - specificity)")
ax.set_ylabel("True positive rate (sensitivity)")
ax.set_title("ROC curve - test set")
ax.legend(loc="lower right", frameon=False)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.01)
show_and_save(fig, "23_roc_curve")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# * ROC: the curve sits clearly above the diagonal, so the model ranks liver
#   patients above non-liver patients far better than chance.
# * AUC (0.761): fair discrimination. It summarises ranking across all
#   thresholds and is insensitive to the class mix, which makes it a good
#   headline metric for comparing models across milestones.
# * Shape: the curve rises steeply at first (clearly abnormal patients are
#   easy) then flattens - reaching high sensitivity requires accepting many
#   false positives. The two marked points show where the default and the
#   sensitivity-policy thresholds sit on that trade-off.

# =============================================================================
# CELL 24: PRECISION RECALL CURVE
# =============================================================================
"""
PRECISION-RECALL CURVE  (Rubric T4.5)
-------------------------------------
Precision: of the records flagged, the share that are liver patients.
Recall   : of all liver patients, the share the model flags.
"""

prec, rec, pr_thr = precision_recall_curve(y_test, test_proba)
pr_auc = average_precision_score(y_test, test_proba)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
axes[0].plot(rec, prec, color=CLR_POS, lw=2, label=f"Baseline LR (AP = {pr_auc:.3f})")
axes[0].axhline(y_test.mean(), color=CLR_NEUTRAL, ls="--", lw=1.2,
                label=f"No-skill = prevalence ({y_test.mean():.3f})")
axes[0].set_xlabel("Recall (sensitivity)")
axes[0].set_ylabel("Precision (PPV)")
axes[0].set_title("Precision-Recall curve - test set")
axes[0].set_ylim(0.6, 1.01)
axes[0].legend(loc="lower left", frameon=False)

axes[1].plot(pr_thr, prec[:-1], color=CLR_POS, lw=2, label="Precision")
axes[1].plot(pr_thr, rec[:-1], color=CLR_NEG, lw=2, label="Recall")
spec_curve = [((test_proba < t) & (y_test.values == 0)).sum() /
              (y_test.values == 0).sum() for t in pr_thr]
axes[1].plot(pr_thr, spec_curve, color="#00b894", lw=2, label="Specificity")
for t in [0.5, SENSITIVE_THRESHOLD]:
    axes[1].axvline(t, color=CLR_NEUTRAL, ls=":", lw=1.2)
    axes[1].text(t, 1.02, f"{t:.2f}", ha="center", fontsize=9, color="#444444")
axes[1].set_xlabel("Decision threshold")
axes[1].set_ylabel("Metric value")
axes[1].set_title("Threshold trade-off")
axes[1].set_ylim(0, 1.08)
axes[1].legend(loc="center left", frameon=False)
show_and_save(fig, "24_precision_recall")

threshold_grid = pd.DataFrame([
    {"Threshold": t, **{k: v for k, v in metric_set(y_test, test_proba, t).items()
                        if k in ["Sensitivity", "Specificity", "Precision (PPV)",
                                 "F1 Score", "FN", "FP"]}}
    for t in [0.3, 0.4, round(SENSITIVE_THRESHOLD, 3), 0.5, 0.6, 0.7]
])
banner("THRESHOLD TRADE-OFF TABLE (descriptive only - not used for selection)")
print(threshold_grid.round(3).to_string(index=False))

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# * Precision never falls below the 0.714 prevalence line and stays above
#   ~0.77 for thresholds of 0.3 and higher, because liver patients are the
#   majority; the meaningful comparison is with that no-skill line.
# * Threshold trade-off: lowering the threshold finds more liver patients
#   (fewer false negatives) but flags more non-liver patients (more false
#   positives and lower specificity). Raising it does the opposite.
# * There is no "correct" threshold from the data alone. It is a business
#   and clinical-governance decision that depends on the cost of a missed
#   case versus the capacity to review false alarms. We recommend that the
#   threshold be set with clinical stakeholders, using validation data, and
#   revisited when the model or population changes. The table above is
#   descriptive and was not used to pick a threshold.

# =============================================================================
# CELL 25: FEATURE IMPORTANCE
# =============================================================================
"""
FEATURE IMPORTANCE  (Rubric T4.5 / T5.3)
----------------------------------------
Because all numeric inputs are standardised, each coefficient is the change
in log-odds for a one-standard-deviation increase (on the log scale for the
log-transformed labs). Odds ratio = exp(coefficient): >1 raises the odds of
"liver patient", <1 lowers them, all else equal.

Caveat: coefficients describe associations learned in this dataset. They are
not causes, and within correlated groups (TB/DB, Sgpt/Sgot, ALB/TP/AG/
Globulin) credit can be split or flipped between members.
"""

feature_names = baseline_model.named_steps["preprocess"].get_feature_names_out()
coefs = baseline_model.named_steps["model"].coef_[0]
importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefs,
    "Odds Ratio (per 1 SD)": np.exp(coefs),
    "|Coefficient|": np.abs(coefs),
    "Direction": np.where(coefs > 0, "Raises odds of liver patient",
                          "Lowers odds of liver patient"),
}).sort_values("|Coefficient|", ascending=False).reset_index(drop=True)
importance.insert(0, "Rank", range(1, len(importance) + 1))
group_map = {"TB": "Bilirubin", "DB": "Bilirubin", "DB_TB_Ratio": "Bilirubin",
             "Sgpt": "Enzymes", "Sgot": "Enzymes", "AST_ALT_Ratio": "Enzymes",
             "Alkphos": "Enzymes", "TP": "Proteins", "ALB": "Proteins",
             "AG_Ratio": "Proteins", "Globulin": "Proteins", "Age": "Demographic",
             "Gender_Male": "Demographic", "Gender_Female": "Demographic"}
importance["Group"] = importance["Feature"].map(group_map)

banner("COEFFICIENT & ODDS RATIO TABLE")
print(importance.round(4).to_string(index=False))
print("\nTotal |coefficient| by clinical group:")
print(importance.groupby("Group")["|Coefficient|"].sum()
      .sort_values(ascending=False).round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 6))
plot_imp = importance.sort_values("Coefficient")
ax.barh(plot_imp["Feature"], plot_imp["Coefficient"],
        color=np.where(plot_imp["Coefficient"] > 0, CLR_POS, CLR_NEG), height=0.6)
ax.axvline(0, color="#191919", lw=1)
for yv, (c, o) in enumerate(zip(plot_imp["Coefficient"],
                                plot_imp["Odds Ratio (per 1 SD)"])):
    ax.text(c + (0.02 if c >= 0 else -0.02), yv, f"OR {o:.2f}",
            va="center", ha="left" if c >= 0 else "right", fontsize=8.5)
ax.set_xlabel("Coefficient (log-odds per 1 SD)  |  blue raises, orange lowers "
              "odds of liver patient")
ax.set_title("Feature ranking - baseline Logistic Regression")
xmax = np.abs(plot_imp["Coefficient"]).max() * 1.35
ax.set_xlim(-xmax, xmax)
show_and_save(fig, "25_feature_importance")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Important drivers (see table for exact values):
# * Direct bilirubin is the strongest positive driver (OR 2.16 per SD).
#   Total bilirubin gets a small weight (OR 1.13) because TB and DB are
#   96% rank-correlated and the model gives the shared credit to DB.
# * SGOT/AST (OR 1.57), SGPT/ALT (OR 1.39) and Alkphos (OR 1.20) raise the
#   estimated odds, consistent with the EDA.
# * Albumin is the strongest negative driver (OR 0.51): higher albumin,
#   lower estimated odds, consistent with preserved synthetic function.
# * Counter-intuitive signs inside the protein group: A/G ratio has a
#   POSITIVE coefficient (OR 1.57) even though it is lower in liver patients
#   in the EDA, and Globulin is strongly positive. ALB, TP, Globulin and A/G
#   are mathematically linked, so the model offsets one against another.
#   That is also why the "Proteins" group has the largest total |coefficient|
#   - large weights cancelling out, not a dominant signal. This is a
#   collinearity artefact and a reason to interpret groups, not single
#   coefficients. Milestone 2 should confirm drivers with permutation
#   importance.
# * Age (OR 1.01) is negligible. The two Gender columns differ by only
#   0.02 in log-odds, so gender has essentially no effect, matching the EDA.
# * None of this is causal. An odds ratio here means "in this data, records
#   with higher X were more often labelled liver patient", nothing more.

# =============================================================================
# CELL 26: KEY FINDINGS
# =============================================================================
"""
KEY FINDINGS  (Rubric T5.1, T5.2, T5.3)
--------------------------------------
Findings are generated from the computed results so the numbers always match
the outputs above. Each has: Observation -> Business Impact -> Recommendation.
"""

tb_row = clinical_compare.set_index("Feature").loc["TB"]
sgot_row = clinical_compare.set_index("Feature").loc["Sgot"]
alb_row = clinical_compare.set_index("Feature").loc["ALB"]
top_marker = clinical_compare.iloc[0]
female_rate = gender_tbl.loc["Female", "% Liver Patient"]
male_rate = gender_tbl.loc["Male", "% Liver Patient"]
burden_low = burden.loc[0, "Liver-patient share"] * 100
burden_high = burden.loc[burden.index.max(), "Liver-patient share"] * 100
city_rng = geo_rates["City"]
top3 = importance.head(3)["Feature"].tolist()

findings = [
    {"#": 1, "Theme": "Data integration",
     "Observation": f"All {len(pq):,} patient IDs matched exactly one Status "
                    "record; all 29 city and 18 used state codes resolved; 0 "
                    "city/state conflicts.",
     "Business Impact": "The supplied files can be trusted to integrate "
                        "cleanly; no records are lost in joining.",
     "Recommendation": "Keep the validate= checks in the production pipeline "
                       "so a future bad feed fails loudly."},
    {"#": 2, "Theme": "Data quality",
     "Observation": f"{rows_with_missing:,} rows ({rows_with_missing / len(pq):.1%}) "
                    f"have at least one missing value; {dup_excl_id} duplicate "
                    f"records and {n_invalid_db} impossible DB > TB values found.",
     "Business Impact": "Dropping incomplete rows would discard >1 in 10 "
                        "records; uncorrected errors would bias the model.",
     "Recommendation": "Use pipeline imputation; feed DB > TB and A/G "
                       "inconsistency checks back to the data owner."},
    {"#": 3, "Theme": "Data provenance risk",
     "Observation": f"{dup_clinical:,} rows ({dup_clinical / len(pq):.1%}) repeat "
                    "an existing clinical profile under a new ID/city; "
                    f"{overlap_rate:.1%} of test rows have a twin in training.",
     "Business Impact": "Negligible for this linear baseline (AUC "
                        f"{seen_auc:.3f} on twins vs {unseen_auc:.3f} unseen), "
                        "but flexible models can memorise twins and inflate "
                        "test scores; effective sample size is smaller than it looks.",
     "Recommendation": "Confirm data lineage with the provider; report "
                       "unseen-profile metrics or group-aware splits in Milestone 2."},
    {"#": 4, "Theme": "Class balance",
     "Observation": f"{target_pct.iloc[0]:.1f}% liver vs {target_pct.iloc[1]:.1f}% "
                    "non-liver; always predicting 'liver' scores "
                    f"{target_pct.iloc[0]:.1f}% accuracy.",
     "Business Impact": "Accuracy is a misleading KPI; prevalence is far higher "
                        "than in a general screening population.",
     "Recommendation": "Report sensitivity, specificity, ROC-AUC and PR-AUC; "
                       "never present probabilities as population risk."},
    {"#": 5, "Theme": "Bilirubin",
     "Observation": f"Median TB is {tb_row['Median (Liver)']:.1f} mg/dL in liver "
                    f"patients vs {tb_row['Median (Non-liver)']:.1f} in non-liver "
                    f"(single-feature AUC {tb_row['Single-feature AUC']:.2f}).",
     "Business Impact": "Bilirubin is one of the strongest available signals.",
     "Recommendation": "Prioritise complete bilirubin capture (TB and DB) in "
                       "data collection."},
    {"#": 6, "Theme": "Liver enzymes",
     "Observation": f"Median SGOT/AST is {sgot_row['Median (Liver)']:.0f} vs "
                    f"{sgot_row['Median (Non-liver)']:.0f} IU/L; "
                    f"strongest single marker overall: {top_marker['Feature']} "
                    f"(AUC {top_marker['Single-feature AUC']:.2f}).",
     "Business Impact": "Enzyme elevation is the clearest pattern separating "
                        "classes, but overlap is large.",
     "Recommendation": "Use enzymes jointly with bilirubin; do not rely on any "
                       "single test."},
    {"#": 7, "Theme": "Proteins",
     "Observation": f"Albumin median is {alb_row['Median (Liver)']:.1f} vs "
                    f"{alb_row['Median (Non-liver)']:.1f} g/dL; total protein is "
                    "almost identical between classes.",
     "Business Impact": "Albumin adds complementary (inverse) information; "
                        "total protein adds little.",
     "Recommendation": "Retain ALB and A/G; review TP's value in Milestone 2 "
                       "feature-importance work."},
    {"#": 8, "Theme": "Demographics",
     "Observation": f"Liver-patient share: female {female_rate:.1f}% vs male "
                    f"{male_rate:.1f}%; median age 45 in both classes; men "
                    "outnumber women ~2.8:1.",
     "Business Impact": "Demographics carry little signal, but women and "
                        "children are under-represented.",
     "Recommendation": "Track subgroup performance (CELL 27) and seek more "
                       "balanced data before any wider use."},
    {"#": 9, "Theme": "Geography",
     "Observation": f"Liver-patient share by city ranges only {city_rng.min():.1%}"
                    f" - {city_rng.max():.1%} (chi-square p = {geo_chi['City']:.2f}).",
     "Business Impact": "Location carries no predictive signal and would only "
                        "add bias risk.",
     "Recommendation": "Exclude geography from models; use it only for "
                       "operational reporting."},
    {"#": 10, "Theme": "Outliers",
     "Observation": f"{any_outlier.mean():.1%} of rows have at least one IQR lab "
                    f"outlier; {eda.loc[any_outlier, 'Target'].mean():.1%} of "
                    "them are liver patients.",
     "Business Impact": "Outliers are the sickest patients - they are signal, "
                        "not noise.",
     "Recommendation": "Keep outliers; control their leverage with log "
                       "transforms, as done here."},
    {"#": 11, "Theme": "Abnormal-test burden",
     "Observation": f"Liver-patient share rises from {burden_low:.0f}% with 0 "
                    f"abnormal LFTs to {burden_high:.0f}% with "
                    f"{burden.index.max()}.",
     "Business Impact": "A simple, explainable story for stakeholders: more "
                        "abnormal tests, more often a liver patient.",
     "Recommendation": "Use the burden view in dashboards and GenAI summaries "
                       "(Milestone 4), with lab-specific limits."},
    {"#": 12, "Theme": "Baseline performance",
     "Observation": f"Test ROC-AUC {m_default['ROC AUC']:.3f}, PR-AUC "
                    f"{m_default['PR AUC (Average Precision)']:.3f}; at 0.50: "
                    f"sensitivity {m_default['Sensitivity']:.1%}, specificity "
                    f"{m_default['Specificity']:.1%}.",
     "Business Impact": f"About {m_default['FN']:,} of {int(y_test.sum()):,} "
                        "liver patients in the test set would be missed at 0.50.",
     "Recommendation": "Treat as a benchmark only; Milestone 2 must improve "
                       "sensitivity without collapsing specificity."},
    {"#": 13, "Theme": "Threshold policy",
     "Observation": f"A threshold of {SENSITIVE_THRESHOLD:.3f} (set on training "
                    f"data) gives sensitivity {m_sensitive['Sensitivity']:.1%} "
                    f"but specificity {m_sensitive['Specificity']:.1%}.",
     "Business Impact": "Higher detection costs many more false alarms and "
                        "reviewer workload.",
     "Recommendation": "Agree the threshold with clinical governance based on "
                       "review capacity and error costs."},
    {"#": 14, "Theme": "Model drivers",
     "Observation": f"Top-ranked coefficients: {', '.join(top3)}; enzymes and "
                    "bilirubin raise, albumin-related features lower the "
                    "estimated odds.",
     "Business Impact": "Drivers match clinical expectations, which supports "
                        "trust and explainability.",
     "Recommendation": "Confirm with permutation importance; interpret "
                       "correlated features as groups, never causally."},
]
findings_df = pd.DataFrame(findings)

banner("KEY FINDINGS")
for f in findings:
    print(f"\n[{f['#']:02d}] {f['Theme'].upper()}")
    print(f"     Observation    : {f['Observation']}")
    print(f"     Business Impact: {f['Business Impact']}")
    print(f"     Recommendation : {f['Recommendation']}")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Fourteen findings cover the full journey: data integration and quality
# (1-3), the shape of the target (4), clinical and demographic patterns
# (5-11), and model behaviour (12-14). The two that matter most for
# decision-makers are #3 (replicated profiles may inflate test results) and
# #12 (the baseline misses a large share of liver patients at the default
# threshold). Both point to the same conclusion: this baseline is a
# benchmark, not a product.

# =============================================================================
# CELL 27: RESPONSIBLE AI
# =============================================================================
"""
RESPONSIBLE AI REVIEW
=====================
We first measure subgroup performance on the test set (where sample sizes
permit), then discuss each Responsible AI dimension with healthcare-specific
examples.
"""

sub = pd.DataFrame({
    "Gender": fe.loc[X_test.index, "Gender"].fillna("Not recorded").values,
    "Age_Group": fe.loc[X_test.index, "Age_Group"].astype(str).values,
    "y": y_test.values,
    "p": test_proba,
})


def subgroup_metrics(frame, col):
    out = []
    for g, d in frame.groupby(col):
        pred = (d["p"] >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(d["y"], pred, labels=[0, 1]).ravel()
        out.append({
            "Dimension": col, "Group": g, "n": len(d),
            "% Liver": d["y"].mean() * 100,
            "Sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
            "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
            "ROC AUC": roc_auc_score(d["y"], d["p"]) if d["y"].nunique() == 2
            else np.nan,
            "Small sample?": "Yes - interpret with caution" if len(d) < 300 else "",
        })
    return out


fairness = pd.DataFrame(subgroup_metrics(sub, "Gender") +
                        subgroup_metrics(sub, "Age_Group"))
banner("SUBGROUP PERFORMANCE (test set, threshold 0.50)")
print(fairness.round(3).to_string(index=False))

"""
1. Fairness
   * Liver-patient prevalence is almost identical for men and women, so a
     fair model should show similar sensitivity for both. It does:
     sensitivity is 59.6% for women and 58.1% for men, ROC-AUC 0.764 vs
     0.759. Across age groups sensitivity stays within 57-60%. No material
     gap at this stage, but sensitivity is uniformly low for everyone.
   * Example: if sensitivity were materially lower for women, female liver
     patients would be missed more often - a direct equity harm.
   * Children (<18) are a small group; results there are unreliable and the
     model should not be used for paediatric records without separate
     validation (reference ranges differ for children).

2. Bias
   * Representation bias: men outnumber women about 2.8 : 1, and only 18 of
     36 states are represented.
   * Label bias: "Liver Patient" status reflects how patients were labelled
     at source (referral, diagnosis practices), which we cannot audit.
   * Sampling bias: a 71% prevalence means the data comes from a clinical
     setting, not the general population.
   * Mitigation: geography excluded; subgroup metrics reported; Milestone 2
     should add subgroup checks to every model comparison.

3. Privacy
   * The data contains no names, but IDs, age, gender and city could
     re-identify a patient when combined (quasi-identifiers).
   * Actions taken: ID and geography excluded from model features; exported
     predictions carry only the pseudonymous ID and no geography.
   * For Milestone 4 (GenAI), no patient-level rows should be sent to an
     external LLM; only aggregated, de-identified results.

4. Transparency
   * Every cleaning and modelling decision is recorded in the decision log
     (exported). Metrics include the unflattering ones (accuracy below the
     majority baseline, 4 in 10 liver patients missed at 0.50).
   * The positive class and threshold are stated explicitly.

5. Explainability
   * Logistic Regression coefficients and odds ratios provide a global view
     of what drives predictions. Per-patient explanations (contribution of
     each feature) can be computed from coefficient x standardised value.
   * Limitation: correlated features split credit, so explanations must be
     given at group level (bilirubin, enzymes, proteins).

6. Healthcare risks
   * Automation bias: clinicians may over-trust a confident score. Outputs
     must be framed as "analytical estimate - for review".
   * False reassurance: a "non-liver" output for a patient with symptoms
     must never delay assessment; many missed liver patients had
     near-normal standard tests (CELL 22).
   * Distribution shift: models trained on a high-prevalence clinical
     sample will produce inflated probabilities in a general population.
   * Scope creep: the model must not be used for diagnosis, treatment
     choice, or triage without clinical validation and regulatory review.
"""

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The baseline is reasonably transparent and avoids the most obvious bias
# channel (geography), but it inherits representation and label biases from
# the data and misses a substantial share of liver patients. Responsible use
# requires: human review of all outputs, explicit "not a diagnosis" language,
# subgroup monitoring, and no use on populations (children, general
# screening) the data does not represent.

# =============================================================================
# CELL 28: BUSINESS RECOMMENDATIONS
# =============================================================================
"""
BUSINESS RECOMMENDATIONS
========================

SHORT TERM (0-3 months) - strengthen the foundation
  1. Data lineage: ask the data provider to explain the replicated clinical
     profiles and confirm how the 30,677 records were produced.
  2. Data-quality rules at source: block DB > TB, check A/G against ALB/TP,
     and make Gender mandatory.
  3. Freeze the evaluation design: reuse the exported train/test IDs in all
     later milestones; add a group-aware split as a robustness check.
  4. Agree success criteria with clinical stakeholders (e.g. minimum
     sensitivity with an acceptable specificity floor) before Milestone 2.

MEDIUM TERM (3-9 months) - improve the model responsibly
  1. Benchmark tree ensembles and boosting against this baseline
     (Milestone 2) on the same split, with cross-validated tuning.
  2. Add calibration analysis and illustrative risk bands, clearly labelled
     as non-clinical.
  3. Standardise subgroup fairness reporting in every model comparison.
  4. Use permutation importance / SHAP to confirm drivers.

LONG TERM (9-18 months) - operationalise with governance
  1. External validation on data from a different site and a realistic
     prevalence before any operational pilot.
  2. Human-in-the-loop decision-support design: the model ranks, a
     clinician decides; every output carries uncertainty and escalation
     guidance.
  3. MLOps: versioned pipelines, drift monitoring, periodic re-validation,
     audit logs.
  4. GenAI assistant (Milestone 4) that explains results grounded in
     approved documents and aggregated data only.
"""

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The priority order is deliberate: trust in the data first, then a better
# model, then operational use. Moving to deployment before resolving data
# lineage and agreeing error tolerances with clinicians would create risk
# without corresponding value.

# =============================================================================
# CELL 29: LIMITATIONS
# =============================================================================
"""
LIMITATIONS
===========

Data limitations
  * Replicated clinical profiles (more than a third of rows) suggest the dataset
    was enlarged from a smaller source; effective sample size is smaller than
    30,075 and test metrics may be optimistic.
  * Only 8 routine lab values; no history, symptoms, imaging, alcohol use,
    medications, viral markers or BMI - all relevant to liver disease.
  * Units and reference ranges are not documented in the files; standard
    units were assumed.
  * High prevalence (71%) - not representative of a general population.
  * Only 18 of 36 states; men over-represented.

Modelling limitations
  * Linear model: cannot capture thresholds or interactions unless
    engineered.
  * Collinearity makes individual coefficients unstable in sign.
  * Default 0.50 threshold is arbitrary; a sensitivity-oriented threshold
    sharply reduces specificity.
  * Probabilities were not calibrated or validated for clinical use.

Assumptions
  * Non-ID duplicate rows are errors (removed).
  * TB is more reliable than DB when DB > TB.
  * Reported A/G ratio is kept as supplied.
  * Missing values are missing at random enough for median/mode imputation;
    the near-identical outcome rate for missing Gender supports this, but it
    is not proven for every column.
  * Status labels are correct.

Risks
  * Over-trust of a moderately accurate model (automation bias).
  * False reassurance from negative predictions.
  * Misuse outside the population represented (children, screening).
  * Metric inflation from profile overlap if not corrected in later
    milestones.
"""

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The limitations do not invalidate the analysis, but they define its scope:
# this is a sound, honest baseline for comparison within this project, not
# evidence that the model would work in a hospital.

# =============================================================================
# CELL 30: FUTURE IMPROVEMENTS
# =============================================================================
"""
FUTURE IMPROVEMENTS
===================

Random Forest (Milestone 2)
  Many decision trees on random subsets of rows and features, averaged.
  Captures non-linear thresholds (e.g. "bilirubin above X AND enzymes above
  Y") without manual engineering; robust to outliers and collinearity; gives
  impurity and permutation importance.

XGBoost / Gradient Boosting (Milestone 2)
  Trees built sequentially, each correcting the previous one's errors.
  Usually the strongest tabular performer; needs careful tuning
  (learning rate, depth, number of trees) and early stopping to avoid
  over-fitting.

Hyperparameter tuning
  GridSearchCV / RandomizedSearchCV on training folds only, with a primary
  metric agreed with stakeholders (e.g. ROC-AUC with a sensitivity floor),
  and modest, justified search spaces. For this baseline: tune C, penalty
  (L1 / elastic-net for automatic feature selection) and class weights.

Explainable AI
  Permutation importance and SHAP values for global and per-patient
  explanations; partial-dependence plots for key labs; calibration curves
  and Brier score for probability reliability.

MLOps deployment
  Persist the fitted Pipeline (joblib), version data and code, track
  experiments (e.g. MLflow), add data-validation gates (schema, ranges,
  DB <= TB), monitor drift and subgroup performance, and require human
  sign-off for every model release.
"""

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The roadmap builds directly on Milestone 1 assets: the same cleaned data,
# the same pipeline pattern, the same exported test IDs, and the same metric
# set - so every future gain can be measured fairly against this baseline.

# =============================================================================
# CELL 31: FINAL CONCLUSION
# =============================================================================

banner("EXECUTIVE CONCLUSION")
conclusion = f"""
OBJECTIVE
  Build a quality-checked analytical dataset and a transparent baseline
  model that estimates liver-disease status from routine patient data.

APPROACH
  Validated and joined 4 files (100% key match), removed {len(removed_dup_ids)}
  duplicates, corrected {n_invalid_db} impossible values, explored
  {len(fe):,} patients, engineered 3 clinically motivated ratio features,
  and trained a class-weighted Logistic Regression inside a leakage-safe
  Pipeline on a stratified 80/20 split (random_state = 42).

FINDINGS
  * Bilirubin, liver enzymes and albumin carry the signal; age, gender and
    geography carry almost none.
  * Outliers are the sickest patients and were kept (log-transformed).
  * About {dup_clinical / len(pq):.0%} of rows repeat a clinical profile;
    {overlap_rate:.0%} of test rows have a twin in training.

PERFORMANCE (test set, positive class = Liver Patient)
  ROC-AUC {m_default['ROC AUC']:.3f} | PR-AUC {m_default['PR AUC (Average Precision)']:.3f} (floor {y_test.mean():.3f})
  @0.50 : sensitivity {m_default['Sensitivity']:.1%}, specificity {m_default['Specificity']:.1%}, precision {m_default['Precision (PPV)']:.1%}
  @{SENSITIVE_THRESHOLD:.3f}: sensitivity {m_sensitive['Sensitivity']:.1%}, specificity {m_sensitive['Specificity']:.1%}
  AUC on test records without a training twin: {unseen_auc:.3f}

RECOMMENDATIONS
  Confirm data lineage; agree a sensitivity target with clinicians; use this
  model as the benchmark for Milestone 2 ensembles; keep humans in the loop.

This is an educational, analytical baseline. It is not a diagnostic tool
and must not be used for clinical decisions.
"""
print(conclusion)

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# Milestone 1 delivers what a later model needs most: trustworthy data, an
# honest benchmark, and a clear record of every decision. The baseline shows
# fair discrimination with clinically sensible drivers, but its sensitivity
# at the default threshold is too low for any operational use. The path
# forward is better models on the same evaluation design, with clinical
# governance over thresholds and use.

# =============================================================================
# CELL 32: EXPORTS
# =============================================================================
"""
EXPORTS  (Rubric T5.4 - reproducibility)
----------------------------------------
Everything needed to review or reproduce Milestone 1 is written to ./outputs.
Exported predictions contain the pseudonymous ID only (no geography), in
line with the privacy approach in CELL 27.
"""

pred_export = pd.DataFrame({
    "ID": fe.loc[X_test.index, "ID"].values,
    "Actual_Target": y_test.values,
    "Actual_Label": y_test.map({1: "Liver Patient", 0: "Non-Liver Patient"}).values,
    "Predicted_Probability": np.round(test_proba, 4),
    "Predicted_Label_@0.50": np.where(test_proba >= 0.5, "Liver Patient",
                                      "Non-Liver Patient"),
    f"Predicted_Label_@{SENSITIVE_THRESHOLD:.3f}": np.where(
        test_proba >= SENSITIVE_THRESHOLD, "Liver Patient", "Non-Liver Patient"),
    "Profile_Seen_In_Train": seen_mask,
    "Note": "Analytical estimate only - not a diagnosis",
})

metrics_export = metrics_table.copy()
metrics_export.index.name = "Metric"

exports = {
    "cleaned_liver_data.csv": fe.drop(columns=["Age_Group"]).assign(
        Age_Group=fe["Age_Group"].astype(str)),
    "data_dictionary.csv": data_dictionary,
    "data_quality_report.csv": dq_report,
    "integration_report.csv": integration_report,
    "before_after_cleaning.csv": before_after.reset_index().rename(
        columns={"index": "Measure"}),
    "outlier_report.csv": outlier_report,
    "train_test_split_ids.csv": split_ids,
    "cv_results_train.csv": cv_table.reset_index().rename(columns={"index": "Metric"}),
    "test_metrics.csv": metrics_export.reset_index(),
    "threshold_tradeoff.csv": threshold_grid,
    "test_predictions.csv": pred_export,
    "feature_importance.csv": importance,
    "subgroup_performance.csv": fairness,
    "key_findings.csv": findings_df,
    "decision_log.csv": pd.DataFrame(DECISION_LOG),
}
for fname, frame in exports.items():
    frame.to_csv(OUTPUT_DIR / fname, index=False)

with open(OUTPUT_DIR / "findings_summary.md", "w", encoding="utf-8") as fh:
    fh.write("# Liver Disease Prediction - Milestone 1 Findings Summary\n\n")
    fh.write("Candidate: Krishna Nagarajan\n\n")
    fh.write("```\n" + conclusion.strip() + "\n```\n\n## Key findings\n\n")
    for f in findings:
        fh.write(f"**{f['#']}. {f['Theme']}**\n\n- Observation: {f['Observation']}\n"
                 f"- Business impact: {f['Business Impact']}\n"
                 f"- Recommendation: {f['Recommendation']}\n\n")
    fh.write("## Decision log\n\n")
    for d in DECISION_LOG:
        fh.write(f"{d['Step']}. **{d['Area']}** - {d['Decision']} "
                 f"(why: {d['Rationale']}; impact: {d['Impact']})\n")

banner("EXPORTED FILES")
for p in sorted(OUTPUT_DIR.rglob("*")):
    if p.is_file():
        print(f"  {str(p):<50} {p.stat().st_size / 1024:>8.1f} KB")

# =============================================================================
# SECTION SUMMARY
# =============================================================================
# The outputs folder contains the cleaned dataset, the data dictionary,
# data-quality and integration reports, the before/after cleaning summary,
# outlier report, exact train/test IDs, cross-validation and test metrics,
# threshold trade-off table, test-set predictions, feature importance,
# subgroup fairness results, key findings, the full decision log, a
# Markdown findings summary and every figure. Together with this script,
# they make Milestone 1 fully reproducible and ready for review.
# =============================================================================
# END OF MILESTONE 1
# =============================================================================
