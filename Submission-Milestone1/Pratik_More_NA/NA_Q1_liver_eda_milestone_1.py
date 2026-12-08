"""
Liver Disease Prediction - Milestone 1 EDA & preprocessing pipeline
Usage:  python liver_eda_pipeline.py [DATA_DIR] [OUT_DIR]
DATA_DIR : folder with the extracted Healthcaredata.zip files (default: Healthcaredata)
OUT_DIR  : where CSVs and plots are written (default: outputs)
Requires : pandas numpy scipy matplotlib seaborn openpyxl
"""
import os, sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats

import os, sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, accuracy_score, f1_score, roc_auc_score, average_precision_score, log_loss,
                             brier_score_loss, balanced_accuracy_score, roc_curve, precision_recall_curve, make_scorer)
import liver_eda_milestone_1 as eda   

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
SEED = 42
NUM = ["Age", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A/G Ratio"]
LAB = [c for c in NUM if c != "Age"]
SKEWED = ["TB", "DB", "Alkphos", "Sgpt", "Sgot"]
PAL = {"Liver Patient": "#c0392b", "Non-Liver Patient": "#2e86c1"}
RENAME = {"Age of the patient": "Age", "Gender of the patient": "Gender", "Total Bilirubin": "TB",
          "Direct Bilirubin": "DB", "Alkphos Alkaline Phosphotase": "Alkphos",
          "Sgpt Alamine Aminotransferase": "Sgpt", "Sgot Aspartate Aminotransferase": "Sgot",
          "Total Protiens": "TP", "ALB Albumin": "ALB", "A/G Ratio Albumin and Globulin Ratio": "A/G Ratio"}


def log(msg): print(f"[pipeline] {msg}")


def save_fig(fig, out, name):
    fig.tight_layout(); fig.savefig(os.path.join(out, "plots", name), dpi=130); plt.close(fig)


# ---------------------------------------------------------------- Task 1: load & validate
def load_data(d):
    df = pd.read_csv(os.path.join(d, r"C:\Users\pratik.more\Downloads\AI_Grad-Milestones\Healthcaredata\Healthcaredata\Liver Patient Dataset.csv"), encoding="latin-1") 
    df.columns = [c.replace("\xa0", " ").strip() for c in df.columns]
    df = df.rename(columns=RENAME)
    status = pd.read_excel(os.path.join(d, r"C:\Users\pratik.more\Downloads\AI_Grad-Milestones\Healthcaredata\Healthcaredata\Status.xlsx"))
    city = pd.read_excel(os.path.join(d, r"C:\Users\pratik.more\Downloads\AI_Grad-Milestones\Healthcaredata\Healthcaredata\Cityname_statecode.xlsx"))
    state = pd.read_excel(os.path.join(d, r"C:\Users\pratik.more\Downloads\AI_Grad-Milestones\Healthcaredata\Healthcaredata\Statecode_name.xlsx"))
    log(f"patients {df.shape} | status {status.shape} | city {city.shape} | state {state.shape}")
    return df, status, city, state


def key_report(left, lk, right, rk, name):
    a, b = left[lk], right[rk]
    return {"join": name, "left_rows": len(left), "right_rows": len(right),
            "left_key_nulls": int(a.isna().sum()), "right_key_nulls": int(b.isna().sum()),
            "left_duplicate_keys": int(a.duplicated().sum()), "right_duplicate_keys": int(b.duplicated().sum()),
            "left_keys_not_in_right": int((~a.isin(b)).sum()), "right_keys_unused": int((~b.isin(a)).sum()),
            "cardinality": ("many" if a.duplicated().any() else "one") + "-to-" + ("many" if b.duplicated().any() else "one")}


def validate(df, status, city, state, out):
    keys = pd.DataFrame([
        key_report(df, "ID", status, "ID", "patients.ID = status.ID"),
        key_report(df, "City_Code", city, "City Code", "patients.City_Code = city.City Code"),
        key_report(df, "State_Code", state, "State Code", "patients.State_Code = state.State Code"),
        key_report(city, "State Code", state, "State Code", "city.State Code = state.State Code")])
    keys.to_csv(f"{out}/eda_join_key_checks.csv", index=False)

    miss = pd.DataFrame({"missing_count": df.isna().sum(), "missing_pct": (df.isna().mean() * 100).round(3),
                         "dtype": df.dtypes.astype(str)})
    miss.to_csv(f"{out}/eda_missing_values.csv")

    rules = {
        "Age <= 0 or > 110": (df.Age <= 0) | (df.Age > 110),
        "Age < 18 (paediatric; keep)": df.Age < 18,
        "TB/DB/Alkphos/Sgpt/Sgot <= 0": (df[["TB", "DB", "Alkphos", "Sgpt", "Sgot"]] <= 0).any(axis=1),
        "TP or ALB <= 0": (df[["TP", "ALB"]] <= 0).any(axis=1),
        "DB > TB (impossible)": df.DB > df.TB,
        "ALB > TP (impossible)": df.ALB > df.TP,
        "A/G ratio <= 0 or > 5": (df["A/G Ratio"] <= 0) | (df["A/G Ratio"] > 5),
        "TB > 30 (extreme, plausible)": df.TB > 30,
        "Sgpt > 1000 (extreme, plausible)": df.Sgpt > 1000,
        "Sgot > 1000 (extreme, plausible)": df.Sgot > 1000,
        "Alkphos > 1000 (extreme)": df.Alkphos > 1000}
    plaus = pd.DataFrame({"n_rows": {k: int(v.sum()) for k, v in rules.items()}})
    plaus["pct"] = (plaus.n_rows / len(df) * 100).round(3)
    plaus.to_csv(f"{out}/eda_plausibility_checks.csv")

    log(f"duplicate rows={df.duplicated().sum()} | duplicate IDs={df.ID.duplicated().sum()} | "
        f"duplicates ignoring ID={df.drop(columns='ID').duplicated().sum()}")
    log(f"rows with >=1 missing feature={(df[NUM + ['Gender']].isna().any(axis=1)).sum()}")
    assert not df.ID.duplicated().any() and not status.ID.duplicated().any(), "duplicate IDs"
    assert set(df.ID) == set(status.ID), "Patient/Status IDs do not match"
    assert status.Status.isin([1, 2]).all(), "Unexpected Status codes"
    return plaus


def merge_all(df, status, city, state):
    n0 = len(df)
    df = df.merge(status, on="ID", how="left", validate="one_to_one")
    df["Status_Label"] = df.Status.map({1: "Liver Patient", 2: "Non-Liver Patient"})
    df["Target_LiverPatient"] = (df.Status == 1).astype(int)          # positive class = Liver Patient
    city_l = city.rename(columns={"City Code": "City_Code", "State Code": "City_State_Code", "City name": "City_Name"})
    city_l["City_Name"] = city_l.City_Name.str.strip().str.title()    # 'kanpur' -> 'Kanpur'
    state_l = state.rename(columns={"State Code": "State_Code", "State Name": "State_Name"})
    df = (df.merge(city_l, on="City_Code", how="left", validate="many_to_one")
            .merge(state_l, on="State_Code", how="left", validate="many_to_one"))
    assert len(df) == n0, "merge changed row count"
    log(f"unmatched city={df.City_Name.isna().sum()} | unmatched state={df.State_Name.isna().sum()} | "
        f"state/city conflicts={(df.State_Code != df.City_State_Code).sum()}")
    return df


# ---------------------------------------------------------------- Task 2: EDA
def run_eda(df, out):
    desc = df[NUM].describe(percentiles=[.01, .25, .5, .75, .99]).T
    desc["IQR"] = desc["75%"] - desc["25%"]; desc["CV"] = desc["std"] / desc["mean"]
    desc["skew"] = df[NUM].skew(); desc["kurtosis"] = df[NUM].kurt(); desc["missing"] = df[NUM].isna().sum()
    desc.round(4).to_csv(f"{out}/eda_descriptive_statistics.csv")

    tgt = df.Status_Label.value_counts().rename("count").to_frame()
    tgt["pct"] = (tgt["count"] / tgt["count"].sum() * 100).round(3)
    tgt.to_csv(f"{out}/eda_target_distribution.csv")
    log(f"class balance: {tgt['pct'].to_dict()}")

    # age by status + age groups
    a1 = df.loc[df.Target_LiverPatient == 1, "Age"].dropna(); a0 = df.loc[df.Target_LiverPatient == 0, "Age"].dropna()
    u, p = stats.mannwhitneyu(a1, a0)
    log(f"age: Mann-Whitney p={p:.3g}, P(liver older)={u / (len(a1) * len(a0)):.3f}")
    df["Age_Group"] = pd.cut(df.Age, [0, 17, 30, 45, 60, 120], labels=["<18", "18-30", "31-45", "46-60", ">60"])
    ag = df.groupby("Age_Group", observed=True).Target_LiverPatient.agg(n="size", liver_patient_rate="mean")
    ag["liver_patient_rate_pct"] = (ag.liver_patient_rate * 100).round(3)
    ag.drop(columns="liver_patient_rate").to_csv(f"{out}/eda_age_group_summary.csv")

    g = df.dropna(subset=["Gender"])
    chi_p = stats.chi2_contingency(pd.crosstab(g.Gender, g.Target_LiverPatient))[1]
    log(f"gender vs status chi-square p={chi_p:.3g}")

    # lab values by status
    rows = []
    for c in LAB:
        x1 = df.loc[df.Target_LiverPatient == 1, c].dropna(); x0 = df.loc[df.Target_LiverPatient == 0, c].dropna()
        u, p = stats.mannwhitneyu(x1, x0)
        rows.append({"variable": c, "liver_median": x1.median(), "nonliver_median": x0.median(),
                     "median_ratio_liver_over_non": x1.median() / x0.median(),
                     "P_liver_gt_non": u / (len(x1) * len(x0)), "mannwhitney_p": p})
    pd.DataFrame(rows).set_index("variable").round(5).to_csv(f"{out}/eda_features_by_status.csv")

    # correlations + VIF
    pear, spear = df[NUM].corr("pearson"), df[NUM].corr("spearman")
    pear.round(4).to_csv(f"{out}/eda_correlation_pearson.csv"); spear.round(4).to_csv(f"{out}/eda_correlation_spearman.csv")
    X = df[NUM].dropna().copy()
    for c in SKEWED: X[c] = np.log1p(X[c])
    Z = (X - X.mean()) / X.std()
    vif = pd.Series(np.diag(np.linalg.inv(Z.corr().values)), index=Z.columns, name="VIF").sort_values(ascending=False)
    vif.round(3).to_csv(f"{out}/eda_vif.csv")
    log(f"highest VIF: {vif.round(1).head(3).to_dict()}")

    # ---- plots
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for ax, c in zip(axes.ravel(), NUM):
        sns.histplot(df[c].dropna(), kde=True, bins=40, ax=ax, color="#3b6ea5")
        ax.axvline(df[c].median(), color="crimson", ls="--"); ax.set_title(f"{c} (skew={df[c].skew():.2f})"); ax.set_xlabel("")
    save_fig(fig, out, "01_distributions.png")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.countplot(data=df, x="Status_Label", order=tgt.index, palette=list(PAL.values()), ax=ax); ax.set_title("Status distribution")
    save_fig(fig, out, "02_target_distribution.png")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    sns.kdeplot(data=df, x="Age", hue="Status_Label", common_norm=False, fill=True, alpha=.3, palette=PAL, ax=axes[0])
    sns.boxplot(data=df, x="Gender", y="Age", hue="Status_Label", palette=PAL, ax=axes[1])
    sns.barplot(data=df, x="Age_Group", y="Target_LiverPatient", color="#7f8c8d", ax=axes[2])
    axes[2].axhline(df.Target_LiverPatient.mean(), color="k", ls="--")
    save_fig(fig, out, "03_age_gender_vs_status.png")

    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
    for ax, c in zip(axes.ravel(), LAB):
        sns.boxplot(data=df, x="Status_Label", y=c, palette=PAL, showfliers=False, ax=ax); ax.set_title(c); ax.set_xlabel("")
    save_fig(fig, out, "04_boxplots_by_status.png")

    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
    for ax, c in zip(axes.ravel(), LAB):
        sns.violinplot(data=df, x="Status_Label", y=c, palette=PAL, inner="quartile", cut=0, ax=ax)
        if c in SKEWED: ax.set_yscale("log")
        ax.set_title(c); ax.set_xlabel("")
    save_fig(fig, out, "05_violin_by_status.png")

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
    for ax, m, t in [(axes[0], pear, "Pearson"), (axes[1], spear, "Spearman")]:
        sns.heatmap(m, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, ax=ax); ax.set_title(t)
    save_fig(fig, out, "06_correlations.png")

    pp = sns.pairplot(df.sample(3000, random_state=SEED), vars=["TB", "DB", "Sgpt", "Sgot", "ALB", "A/G Ratio"],
                      hue="Status_Label", palette=PAL, corner=True, plot_kws=dict(alpha=.35, s=14))
    pp.figure.savefig(os.path.join(out, "plots", "07_pairplot.png"), dpi=110); plt.close("all")
    return tgt


# ---------------------------------------------------------------- Task 3: clean & preprocess
def preprocess(df, out):
    clean = df.copy()
    # missing values: median for numerics (+ *_missing flags), explicit 'Unknown' for Gender; no rows dropped.
    for c in NUM: clean[f"{c}_missing"] = clean[c].isna().astype(int)
    clean[NUM] = clean[NUM].fillna(clean[NUM].median())
    clean["Gender"] = clean.Gender.fillna("Unknown")
    # NOTE: medians use the full table for this EDA file; in modelling fit imputers on TRAIN only.

    # outlier review: flag, don't delete (extreme values are clinically plausible and carry signal)
    clean["Flag_TB_extreme"] = (clean.TB > 30).astype(int)
    clean["Flag_Sgpt_extreme"] = (clean.Sgpt > 1000).astype(int)
    clean["Flag_Sgot_extreme"] = (clean.Sgot > 1000).astype(int)
    clean["Flag_Alk_extreme"] = (clean.Alkphos > 1000).astype(int)
    clean["Flag_DB_gt_TB"] = (df.DB > df.TB).astype(int)

    rows = []
    for c in NUM:
        x = clean[c]; q1, q3 = x.quantile(.25), x.quantile(.75); i = q3 - q1
        lx = np.log1p(x); l1, l3 = lx.quantile(.25), lx.quantile(.75); li = l3 - l1
        rows.append({"variable": c, "skew_raw": x.skew(), "skew_log1p": lx.skew(),
                     "outliers_IQR_raw": int(((x < q1 - 1.5 * i) | (x > q3 + 1.5 * i)).sum()),
                     "outliers_IQR_log": int(((lx < l1 - 1.5 * li) | (lx > l3 + 1.5 * li)).sum()),
                     "p99": x.quantile(.99), "max": x.max()})
    pd.DataFrame(rows).set_index("variable").round(4).to_csv(f"{out}/eda_outlier_summary.csv")

    # encoding + log features (scaling is deliberately NOT applied: fit scalers on train inside a Pipeline)
    clean["Gender_Male"] = (clean.Gender == "Male").astype(int)
    clean["Gender_Unknown"] = (clean.Gender == "Unknown").astype(int)
    clean["Age_Group"] = pd.cut(clean.Age, [0, 17, 30, 45, 60, 120], labels=["<18", "18-30", "31-45", "46-60", ">60"]).astype(str)
    for c in SKEWED: clean[f"log_{c}"] = np.log1p(clean[c])

    geo = clean.groupby("State_Name").agg(patients=("ID", "size"), liver_patient_rate=("Target_LiverPatient", "mean"))
    geo["liver_patient_rate_pct"] = (geo.liver_patient_rate * 100).round(3)
    geo.drop(columns="liver_patient_rate").sort_values("patients", ascending=False).to_csv(f"{out}/eda_state_summary.csv")

    front = ["ID", "Age", "Age_Group", "Gender", "Gender_Male", "Gender_Unknown", *LAB[:], "State_Code", "State_Name",
             "City_Code", "City_Name", "Status", "Status_Label", "Target_LiverPatient"]
    cols = (front + [c for c in clean if c.endswith("_missing")] + [c for c in clean if c.startswith("Flag_")]
            + [f"log_{c}" for c in SKEWED])
    clean = clean[cols]
    assert clean[NUM + ["Gender"]].isna().sum().sum() == 0
    clean.to_csv(f"{out}/liver_cleaned_dataset.csv", index=False)
    log(f"saved liver_cleaned_dataset.csv {clean.shape}")
    return clean


def decision_log(out):
    rows = [
        ("File encoding", "CSV not UTF-8 (NBSP bytes)", "Read as latin-1; clean and rename headers"),
        ("Join: Status", "ID unique, identical ID sets", "Merged with validate=one_to_one"),
        ("Target", "Status 1=Liver Patient, 2=Non-Liver", "Target_LiverPatient = 1 if Status==1 (positive class)"),
        ("Join: City/State", "Many-to-one, all codes match, no state/city conflicts", "Merged with validate=many_to_one; 'kanpur' title-cased"),
        ("Duplicates", "No duplicate IDs; 602 rows identical ignoring ID", "Kept; review before train/test split"),
        ("Missing values", "~1.5-2.6% per column; 11.5% of rows miss >=1 value", "Median impute + *_missing flags; Gender -> 'Unknown'; no rows dropped"),
        ("Impossible values", "DB > TB in 134 rows", "Flag_DB_gt_TB; kept"),
        ("Extreme values", "Plausible in severe disease; all liver patients for TB/Sgpt/Sgot extremes", "Flagged, not removed; log1p copies added"),
        ("Scaling", "Would leak test info if fit on all rows", "Not applied; use Pipeline + StandardScaler fit on train"),
        ("Geography", "No univariate association with status", "Decoded for description; recommend excluding from model features"),
        ("ID", "Identifier only", "Keep for traceability; exclude from model features")]
    pd.DataFrame(rows, columns=["Area", "Finding", "Decision"]).to_csv(f"{out}/eda_decision_log.csv", index=False)


def main(data_dir="Healthcaredata", out="outputs"):
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)
    np.random.seed(SEED)
    df, status, city, state = load_data(data_dir)
    validate(df, status, city, state, out)
    df = merge_all(df, status, city, state)
    run_eda(df, out)
    preprocess(df, out)
    decision_log(out)
    log(f"done. files in '{out}': {sorted(os.listdir(out))}")


warnings.filterwarnings("ignore")
SEED = 42
BASE = ["Age", "Gender", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A/G Ratio"]
ENG = BASE + ["Globulin", "AST_ALT_Ratio"]
SK = ["TB", "DB", "Alkphos", "Sgpt", "Sgot"]
LAB = ["TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A/G Ratio"]
log = eda.log


# ---------------------------------------------------------------- T4.1 / T4.2: features
def feature_decisions(out):
    pd.DataFrame([
        ["ID", "Exclude", "Row identifier; no clinical meaning"],
        ["Status, Status_Label, Target_LiverPatient", "Exclude", "These are the target (leakage)"],
        ["State_Code/Name, City_Code/Name", "Exclude", "No association with target; site/fairness/privacy concerns"],
        ["Age, Gender", "Include", "Standard demographics (little signal here)"],
        ["TB, DB, Alkphos, Sgpt, Sgot, TP, ALB, A/G Ratio", "Include", "Core measurements; log1p on the 5 skewed ones"],
        ["Globulin = TP - ALB", "Candidate", "Row-wise formula (no leakage); redundant with TP and ALB"],
        ["AST_ALT_Ratio = Sgot / Sgpt", "Candidate", "Row-wise formula (no leakage); redundant with Sgot and Sgpt"]],
        columns=["Field(s)", "Decision", "Reason"]).to_csv(f"{out}/m1_feature_decisions.csv", index=False)


def add_engineered(df):
    fe = df.copy()
    fe["Globulin"] = fe.TP - fe.ALB
    fe["AST_ALT_Ratio"] = fe.Sgot / fe.Sgpt
    return fe


# ---------------------------------------------------------------- T4.4: leakage-safe pipeline
def build_pipeline(features, class_weight=None):
    skewed = [c for c in SK + ["AST_ALT_Ratio"] if c in features]
    linear = [c for c in features if c not in skewed + ["Gender"]]
    pre = ColumnTransformer([
        ("log", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), skewed),
        ("lin", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), linear),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("oh", OneHotEncoder(drop="first", handle_unknown="ignore"))]), ["Gender"])])
    return Pipeline([("prep", pre), ("clf", LogisticRegression(C=1.0, max_iter=2000, class_weight=class_weight, random_state=SEED))])


def specificity(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return tn / (tn + fp)


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"threshold": thr, "TP": tp, "FP": fp, "TN": tn, "FN": fn, "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred), "precision": tp / (tp + fp) if tp + fp else np.nan,
            "recall_sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p)}


# ---------------------------------------------------------------- redundancy + group ids
def lab_profile_groups(fe):
    """Group id = exact lab profile. Rows missing a few labs are matched to the profile agreeing on all observed values."""
    G = fe[LAB]; complete = G.notna().all(axis=1)
    prof = G[complete].drop_duplicates().reset_index(drop=True); prof["gid"] = np.arange(len(prof))
    gid = pd.Series(-1, index=fe.index, dtype=int)
    gid[complete] = G[complete].merge(prof, on=LAB, how="left")["gid"].values
    pv, nxt = prof[LAB].values, len(prof)
    for idx in G.index[~complete]:
        row = G.loc[idx].values.astype(float); obs = ~np.isnan(row)
        match = np.where((pv[:, obs] == row[obs]).all(axis=1))[0] if obs.any() else np.array([], dtype=int)
        if len(match): gid[idx] = match[0]
        else: gid[idx] = nxt; nxt += 1
    log(f"distinct complete lab profiles={len(prof)} of {complete.sum()} complete rows | groups={gid.nunique()}")
    return gid


# ---------------------------------------------------------------- main workflow
def main(data_dir="Healthcaredata", out="outputs"):
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)
    np.random.seed(SEED)
    df, status, city, state = eda.load_data(data_dir)
    df = eda.merge_all(df, status, city, state)
    fe = add_engineered(df)
    feature_decisions(out)
    y = fe.Target_LiverPatient

    # T4.3 stratified 80/20 split, fixed seed (test set untouched until the final evaluation)
    X_tr, X_te, y_tr, y_te = train_test_split(fe[ENG + ["ID"]], y, test_size=0.2, stratify=y, random_state=SEED)
    assert set(X_tr.ID).isdisjoint(X_te.ID)
    log(f"train {X_tr.shape} test {X_te.shape} | positive rate train {y_tr.mean():.3f} test {y_te.mean():.3f}")
    pd.concat([pd.DataFrame({"ID": X_tr.ID, "split": "train"}), pd.DataFrame({"ID": X_te.ID, "split": "test"})]
              ).sort_values("ID").to_csv(f"{out}/m1_train_test_split_ids.csv", index=False)

    # T4.4 model comparison by 5-fold stratified CV on TRAIN only
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "recall": "recall", "precision": "precision",
               "f1": "f1", "specificity": make_scorer(specificity), "neg_log_loss": "neg_log_loss"}
    cands = {"LR (base features, no weighting)": (BASE, None),
             "LR (base features, balanced weights)": (BASE, "balanced"),
             "LR (+engineered, balanced weights)": (ENG, "balanced")}
    rows = []
    for name, (feats, cw) in cands.items():
        r = cross_validate(build_pipeline(feats, cw), X_tr[feats], y_tr, cv=cv, scoring=scoring, n_jobs=-1)
        row = {"model": name}
        for k in scoring: row[f"{k}_mean"], row[f"{k}_sd"] = r[f"test_{k}"].mean(), r[f"test_{k}"].std()
        rows.append(row)
    cvr = pd.DataFrame(rows).set_index("model")
    cvr["log_loss_mean"], cvr["log_loss_sd"] = -cvr.pop("neg_log_loss_mean"), cvr.pop("neg_log_loss_sd")
    cvr.round(5).to_csv(f"{out}/m1_cv_model_comparison.csv")
    print(cvr[[c for c in cvr if c.endswith("_mean")]].round(4).to_string())

    # pre-declared rule: keep engineered features only if CV PR-AUC gain > one fold SD
    b, e = cvr.loc["LR (base features, balanced weights)"], cvr.loc["LR (+engineered, balanced weights)"]
    use_eng = (e.pr_auc_mean - b.pr_auc_mean) > max(b.pr_auc_sd, e.pr_auc_sd)
    feats = ENG if use_eng else BASE
    log(f"engineered features kept: {use_eng} (gain {e.pr_auc_mean - b.pr_auc_mean:+.4f})")
    model = build_pipeline(feats, "balanced").fit(X_tr[feats], y_tr)

    # T4.5 test-set evaluation (positive class = Liver Patient)
    p = model.predict_proba(X_te[feats])[:, 1]
    m = metrics(y_te, p)
    pd.DataFrame([m], index=["test"]).T.round(5).to_csv(f"{out}/m1_baseline_test_metrics.csv")
    cm = pd.DataFrame(confusion_matrix(y_te, (p >= .5).astype(int)), index=["Actual: Non-Liver", "Actual: Liver"],
                      columns=["Pred: Non-Liver", "Pred: Liver"])
    cm.to_csv(f"{out}/m1_baseline_confusion_matrix.csv")
    pd.DataFrame({"ID": X_te.ID.values, "y_true": y_te.values, "prob_liver_patient": p.round(5),
                  "pred_at_0.5": (p >= .5).astype(int)}).to_csv(f"{out}/m1_baseline_test_predictions.csv", index=False)
    print(pd.Series(m).round(4).to_string()); print(cm.to_string())

    # thresholds: out-of-fold on train (selection-safe) + test (descriptive only)
    oof = cross_val_predict(build_pipeline(feats, "balanced"), X_tr[feats], y_tr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    th = []
    for t in [.3, .4, .5, .6, .7]:
        a, c = metrics(y_tr, oof, t), metrics(y_te, p, t)
        th.append({"threshold": t, "train_OOF_recall": a["recall_sensitivity"], "train_OOF_specificity": a["specificity"],
                   "train_OOF_precision": a["precision"], "test_recall": c["recall_sensitivity"],
                   "test_specificity": c["specificity"], "test_precision": c["precision"], "test_FN": c["FN"], "test_FP": c["FP"]})
    pd.DataFrame(th).set_index("threshold").round(4).to_csv(f"{out}/m1_threshold_analysis.csv")

    # coefficients (standardised features; association, not causation)
    names = [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]
    coef = pd.DataFrame({"feature": names, "coef_log_odds_per_SD": model.named_steps["clf"].coef_[0]})
    coef["odds_ratio_per_SD"] = np.exp(coef.coef_log_odds_per_SD)
    coef = coef.sort_values("coef_log_odds_per_SD", key=abs, ascending=False)
    coef.round(5).to_csv(f"{out}/m1_baseline_coefficients.csv", index=False)

    # redundancy + group-aware sensitivity split (recommended for Milestone 2)
    prof = fe.dropna(subset=LAB).groupby(LAB).size()
    lab_key = lambda idx: fe.loc[idx, LAB].fillna(-999).astype(str).agg("|".join, axis=1)
    tr_keys, te_lab = set(lab_key(X_tr.index)), lab_key(X_te.index)
    log(f"distinct lab profiles={len(prof)} | test rows with a lab twin in train = {te_lab.isin(tr_keys).mean() * 100:.1f}%")
    gid = lab_profile_groups(fe)
    tr_i, te_i = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(fe, y, groups=gid))
    assert set(gid.iloc[tr_i]).isdisjoint(set(gid.iloc[te_i]))
    gm = build_pipeline(feats, "balanced").fit(fe.iloc[tr_i][feats], y.iloc[tr_i])
    mg = metrics(y.iloc[te_i], gm.predict_proba(fe.iloc[te_i][feats])[:, 1])
    cmp_ = pd.DataFrame({"stratified random split (primary)": m, "group-aware split (sensitivity)": mg})
    cmp_.round(4).to_csv(f"{out}/m1_baseline_group_split_comparison.csv")
    pd.DataFrame({"ID": fe.ID.values, "lab_profile_group": gid.values,
                  "split_group_aware": np.where(np.isin(np.arange(len(fe)), te_i), "test", "train")}
                 ).to_csv(f"{out}/m1_group_aware_split_ids.csv", index=False)
    print(cmp_.loc[["recall_sensitivity", "specificity", "roc_auc", "pr_auc"]].round(3).to_string())

    # plots
    pal = {"Liver Patient": "#c0392b", "Non-Liver Patient": "#2e86c1"}
    fig, ax = plt.subplots(1, 4, figsize=(22, 4.8))
    sns.heatmap(cm.values, annot=True, fmt=",d", cmap="Blues", cbar=False, xticklabels=cm.columns, yticklabels=cm.index, ax=ax[0])
    ax[0].set_title("Confusion matrix (test, thr=0.5)")
    fpr, tpr, _ = roc_curve(y_te, p); ax[1].plot(fpr, tpr, color="#c0392b", label=f"AUC={m['roc_auc']:.3f}")
    ax[1].plot([0, 1], [0, 1], "k--"); ax[1].set_title("ROC"); ax[1].legend()
    pr, rc, _ = precision_recall_curve(y_te, p); ax[2].plot(rc, pr, color="#2e86c1", label=f"PR-AUC={m['pr_auc']:.3f}")
    ax[2].axhline(y_te.mean(), color="k", ls="--"); ax[2].set_title("Precision-recall"); ax[2].legend()
    sns.histplot(x=p, hue=y_te.map({1: "Liver Patient", 0: "Non-Liver Patient"}), palette=pal, bins=30, element="step", ax=ax[3])
    ax[3].axvline(.5, color="k", ls="--"); ax[3].set_title("Score distribution by true class")
    eda.save_fig(fig, out, "08_baseline_evaluation.png")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=coef, y="feature", x="coef_log_odds_per_SD", color="#7f8c8d", ax=ax); ax.axvline(0, color="k")
    ax.set_title("LR coefficients (standardised)"); eda.save_fig(fig, out, "09_baseline_coefficients.png")
    log("done.")


if __name__ == "__main__":
    main(*sys.argv[1:3])