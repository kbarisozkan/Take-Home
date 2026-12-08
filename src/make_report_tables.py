"""Generate LaTeX tables (report/tables/*.tex) and number macros from the stored results.

Every number in the report tables and every number macro used in the report text is read from
results/tables/*.csv, results/models/*.json, data/*.json, results/environment.txt or the source
configuration. Nothing is typed by hand. Run from the project root:

    python -m src.make_report_tables

then compile the report:  cd report && latexmk -pdf main.tex
"""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import pandas as pd

from src.config import CV_FOLDS, DATA_DIR, ROOT, SEED, TABLES_DIR

REPORT_DIR = ROOT / "report"
OUT_DIR = REPORT_DIR / "tables"
MODELS_DIR = ROOT / "results" / "models"

ADULT_LABELS = {"dummy": "Dummy (most frequent)", "logreg": "Logistic Regression", "naive_bayes": "Naive Bayes",
                "knn": "k-NN", "tree": "Decision Tree", "forest": "Random Forest", "adaboost": "AdaBoost",
                "gboost": "Gradient Boosting"}
Q3_LABELS = {"dummy": "Dummy (mean)", "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso", "tree": "Decision Tree",
             "forest": "Random Forest"}
SHORT_LABELS = {"dummy": "Dummy", "logreg": "LR", "naive_bayes": "NB", "knn": "k-NN", "tree": "DT", "forest": "RF",
                "adaboost": "AdaBoost", "gboost": "GB"}
CRIT_LABELS = {"cv_macro_f1": "CV macro-F1", "mcar_mean_macro_f1": "MCAR mean macro-F1 (rates 0--0.5)",
               "interpretability": "Interpretability (1--5)", "train_time": "Training time (log10 s, inverted)",
               "inference_time": "Inference time (log10 s, inverted)",
               "implementation": "Implementation simplicity (1--5)"}
# Q2e: number of misclassified validation rows of each error type shown in the report table
# (rows with the largest distance between P(>50K) and the 0.5 threshold).
N_ERRORS_PER_TYPE = 5
# Q3e: number of largest validation residuals of the selected model shown in the report table
N_TOP_RESIDUALS = 10

UNICODE = {"–": "--", "—": "---", "−": "$-$", "×": r"$\times$", "≥": r"$\geq$", "≤": r"$\leq$", "±": r"$\pm$",
           "→": r"$\rightarrow$", "·": r"$\cdot$", "²": r"$^2$", "…": r"\dots{}", "≈": r"$\approx$"}

MACROS: dict[str, str] = {}


# ------------------------------------------------------------------ helpers
def esc(x) -> str:
    """Escape text for LaTeX (also maps a few Unicode symbols)."""
    s = str(x)
    out = []
    for ch in s:
        if ch in "\\":
            out.append(r"\textbackslash{}")
        elif ch == "_":
            out.append(r"\_\allowbreak{}")   # long identifiers may break after an underscore
        elif ch in "&%$#{}":
            out.append("\\" + ch)
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch in UNICODE:
            out.append(UNICODE[ch] + (r"\allowbreak{}" if ch == "×" else ""))
        else:
            out.append(ch)
    return "".join(out)


def is_missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def num(x, d: int = 4) -> str:
    """Number with d decimals; NaN -> '--'."""
    if is_missing(x):
        return "--"
    return f"{float(x):.{d}f}".replace("-", "$-$") if float(x) < 0 else f"{float(x):.{d}f}"


def integer(x) -> str:
    if is_missing(x):
        return "--"
    return f"{int(round(float(x))):,}".replace(",", "{,}")


def pm(m, s, d: int = 4) -> str:
    return f"{num(m, d)} $\\pm$ {num(s, d)}"


def pct(x, d: int = 2) -> str:
    return "--" if is_missing(x) else num(x, d)


def params(js) -> str:
    """JSON parameter string -> 'key=value, ...' (null -> None)."""
    if is_missing(js):
        return "--"
    d = json.loads(js) if isinstance(js, str) else js
    if not d:
        return "--"
    parts = []
    for k, v in d.items():
        v = "None" if v is None else v
        parts.append(f"{k}={v}")
    return esc(", ".join(parts))


def tt(s) -> str:
    return r"\texttt{" + esc(s) + "}"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / f"{name}.csv")


def jload(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def source(*names: str) -> str:
    return "Source: " + ", ".join(tt(n if "." in n else n + ".csv") for n in names) + "."


def macro(name: str, value: str) -> None:
    assert re.fullmatch(r"[A-Za-z]+", name), name
    MACROS[name] = value


def utc(s: str) -> str:
    """ISO time stamp -> 'YYYY-MM-DD HH:MM:SS UTC'."""
    return s.replace("T", " ").replace("+00:00", "") + " UTC"


def write_table(name: str, header: list[str], rows: list, colspec: str, caption: str, label: str,
                size: str = r"\small", note: str | None = None, x: bool = False, placement: str = "htbp") -> None:
    """Write a booktabs table float. A row equal to 'MIDRULE' inserts a \\midrule.

    x=True: tabularx over the line width. Otherwise a tabular that is shrunk to the line width only if it is
    wider (adjustbox max width)."""
    env = "tabularx" if x else "tabular"
    begin = rf"\begin{{tabularx}}{{\linewidth}}{{{colspec}}}" if x else rf"\begin{{tabular}}{{{colspec}}}"
    lines = [rf"\begin{{table}}[{placement}]", r"\centering", size, rf"\caption{{{caption}}}", rf"\label{{{label}}}"]
    if not x:
        lines.append(r"\begin{adjustbox}{max width=\linewidth}")
    lines += [begin, r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "MIDRULE" else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", rf"\end{{{env}}}"]
    if not x:
        lines.append(r"\end{adjustbox}")
    if note:
        lines += [r"\par\smallskip", r"\parbox{\linewidth}{\footnotesize " + note + "}"]
    lines.append(r"\end{table}")
    (OUT_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ section 1: datasets
def datasets() -> None:
    a_meta = jload(DATA_DIR / "raw" / "adult_openml_v2_metadata.json")
    c_meta = jload(DATA_DIR / "raw" / "california_housing_metadata.json")
    a_split = jload(DATA_DIR / "splits.json")
    c_split = jload(DATA_DIR / "splits_q3.json")
    audit = read("q1_audit")
    q3a = read("q3_audit")

    def aval(scope, section, variable, metric):
        r = audit[(audit.scope == scope) & (audit.section == section) & (audit.variable == variable)
                  & (audit.metric == metric)]
        return r.value.iloc[0] if len(r) else None

    n_feat = aval("full", "dataset", "-", "n_model_features")
    n_raw = aval("full", "dataset", "-", "n_raw_features")
    excluded = aval("full", "dataset", "-", "excluded_from_model")
    q3_nf = q3a[(q3a.section == "dataset") & (q3a.metric == "n_features")].value.iloc[0]
    sizes_a, sizes_c = a_split["sizes"], c_split["sizes"]
    rows = [
        ["Adult (Q1, Q2, Q4, Q5)", esc(f"OpenML id {a_meta['openml_id']}, version {a_meta['version']}"),
         integer(a_meta["n_rows"]), f"{n_raw} raw / {n_feat} used", esc(f"{a_split['target']} (positive: {a_split['positive_label']})"),
         f"{integer(sizes_a['train'])} / {integer(sizes_a['val'])} / {integer(sizes_a['test'])}"],
        ["California Housing (Q3)", esc("scikit-learn fetch_california_housing"), integer(c_meta["n_rows"]),
         f"{q3_nf}", esc(f"{c_meta['target']} ({c_meta['target_unit']})"),
         f"{integer(sizes_c['train'])} / {integer(sizes_c['val'])} / {integer(sizes_c['test'])}"],
    ]
    write_table("datasets", ["Dataset", "Source", "Rows", "Features", "Target", "Train / val / test"], rows,
                r">{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}X r"
                r">{\raggedright\arraybackslash}p{1.6cm}>{\raggedright\arraybackslash}p{2.6cm}r",
                "Datasets, sizes and fixed partitions. " + source("adult_openml_v2_metadata.json",
                "california_housing_metadata.json", "splits.json", "splits_q3.json", "q1_audit", "q3_audit"),
                "tab:datasets", x=True, size=r"\footnotesize")

    macro("NTotal", integer(a_meta["n_rows"]))
    macro("NTrain", integer(sizes_a["train"]))
    macro("NVal", integer(sizes_a["val"]))
    macro("NTest", integer(sizes_a["test"]))
    macro("NRawFeatures", str(n_raw))
    macro("NModelFeatures", str(n_feat))
    macro("ExcludedFeatures", esc(excluded.replace(";", ", ")))
    macro("AdultOpenmlId", str(a_meta["openml_id"]))
    macro("AdultVersion", str(a_meta["version"]))
    macro("AdultDownloaded", esc(utc(a_meta["downloaded_utc"])))
    macro("AdultSplitMethod", esc(a_split["method"]))
    macro("AdultSplitCreated", esc(utc(a_split["created_utc"])))
    macro("QThreeTotal", integer(c_meta["n_rows"]))
    macro("QThreeTrain", integer(sizes_c["train"]))
    macro("QThreeVal", integer(sizes_c["val"]))
    macro("QThreeTest", integer(sizes_c["test"]))
    macro("QThreeFeatures", str(q3_nf))
    macro("QThreeUnit", esc(c_meta["target_unit"]))
    macro("QThreeSource", esc(c_meta["source"]))
    macro("QThreeSplitMethod", esc(c_split["method"]))
    macro("QThreeDownloaded", esc(utc(c_meta["downloaded_utc"])))
    macro("PosPctFull", pct(float(aval("full", "class_distribution", "class", "pct[>50K]"))))
    macro("ImbalanceRatio", num(float(aval("full", "class_distribution", "class", "imbalance_ratio_major_to_minor")), 3))
    macro("Seed", str(SEED))
    macro("SplitSeed", str(a_split["seed"]))
    macro("CVFolds", str(CV_FOLDS))
    macro("CVMethod", esc(jload(DATA_DIR / "cv_folds_train.json")["method"]))
    macro("QThreeCVMethod", esc(jload(DATA_DIR / "cv_folds_q3_train.json")["method"]))


# ------------------------------------------------------------------ section 2: Q1 audit, split, preprocessing, leakage
def q1_tables() -> None:
    audit = read("q1_audit")

    def aval(scope, section, variable, metric):
        r = audit[(audit.scope == scope) & (audit.section == section) & (audit.variable == variable)
                  & (audit.metric == metric)]
        return r.value.iloc[0] if len(r) else None

    def cell(v, kind):
        if v is None:
            return "--"
        return integer(v) if kind == "int" else num(float(v), 3) if kind == "f3" else esc(v)

    spec = [
        ("Rows", "dataset", "-", "n_rows", "int"),
        ("Duplicate rows (all columns incl. target)", "duplicates", "all columns", "n_duplicate_rows", "int"),
        ("Duplicate rows (14 raw features)", "duplicates", "raw features", "n_duplicate_rows", "int"),
        ("Duplicate rows (model features)", "duplicates", "model features", "n_duplicate_rows", "int"),
        ("Duplicate rows (model features + target)", "duplicates", "model features+target", "n_duplicate_rows", "int"),
        ("Class $\\leq$50K: count", "class_distribution", "class", "count[<=50K]", "int"),
        ("Class $\\leq$50K: \\%", "class_distribution", "class", "pct[<=50K]", "f3"),
        ("Class $>$50K: count", "class_distribution", "class", "count[>50K]", "int"),
        ("Class $>$50K: \\%", "class_distribution", "class", "pct[>50K]", "f3"),
        ("Imbalance ratio (majority/minority)", "class_distribution", "class", "imbalance_ratio_major_to_minor", "f3"),
        ("Rows with any missing value", "missing", "-", "rows_with_any_missing", "int"),
        ("capital-gain $=$ 99999 (rows)", "special_values", "capital-gain", "n_eq_99999", "int"),
        ("capital-gain: next largest value", "special_values", "capital-gain", "next_largest_value", "int"),
        ("age $=$ 90 (rows)", "special_values", "age", "n_eq_90", "int"),
        ("hours-per-week $=$ 99 (rows)", "special_values", "hours-per-week", "n_eq_99", "int"),
        ("capital-gain and capital-loss both non-zero", "special_values", "capital-gain&capital-loss", "n_both_nonzero", "int"),
        ("relationship $=$ Husband and sex $=$ Female", "problematic", "relationship/sex", "Husband&Female", "int"),
        ("relationship $=$ Wife and sex $=$ Male", "problematic", "relationship/sex", "Wife&Male", "int"),
        ("education $\\leftrightarrow$ education-num one-to-one", "problematic", "education/education-num", "one_to_one_mapping", "txt"),
    ]
    rows = [[label, cell(aval("full", s, v, m), k), cell(aval("train", s, v, m), k)] for label, s, v, m, k in spec]
    write_table("q1_audit_summary", ["Item", "Full data", "Training partition"], rows, "lrr",
                "Adult dataset audit: duplicates, class distribution, special codes and inconsistencies. "
                + source("q1_audit"), "tab:q1-audit-summary")

    var = read("q1_audit_variables")
    num_rows, cat_rows, flag_rows = [], [], []
    for _, r in var.iterrows():
        used = "yes" if r.used_in_model else "no"
        if not is_missing(r["flags"]):
            flag_rows.append([esc(r.variable), esc(r.kind), esc(r["flags"])])
        if r.kind == "numeric":
            num_rows.append([esc(r.variable), used, integer(r.n_unique_full), pct(r.pct_missing_full),
                             num(r.train_min, 0), num(r.train_median, 1), num(r.train_max, 0), num(r.train_skew, 3),
                             pct(r.train_pct_zero), integer(r.train_n_iqr_outliers)])
        else:
            cat_rows.append([esc(r.variable), used, integer(r.train_n_levels), pct(r.pct_missing_full),
                             pct(r.pct_missing_train), esc(r.train_top_level), pct(r.train_top_level_pct),
                             integer(r.train_n_levels_lt_1pct), integer(r.train_n_levels_lt_10_rows)])
    write_table("q1_audit_numeric",
                ["Variable", "Used", "Unique", "Miss.\\%", "Min", "Median", "Max", "Skew", "\\% zero", "IQR outliers"],
                num_rows, r"lcrrrrrrrr",
                "Numeric variables of the Adult dataset. Unique values and missing share on the full data; "
                "minimum, median, maximum, skewness, share of zeros and number of 1.5$\\cdot$IQR outliers on the "
                "training partition. " + source("q1_audit_variables"), "tab:q1-audit-numeric", size=r"\footnotesize")
    write_table("q1_audit_categorical",
                ["Variable", "Used", "Levels", "Miss.\\% full", "Miss.\\% train", "Top level", "Top \\%",
                 "Levels $<$1\\%", "Levels $<$10 rows"],
                cat_rows, r"lcrrrlrrr",
                "Categorical variables of the Adult dataset (levels and level shares on the training partition). "
                + source("q1_audit_variables"), "tab:q1-audit-categorical", size=r"\footnotesize")
    write_table("q1_audit_flags", ["Variable", "Kind", "Audit flag"], flag_rows, r"ll>{\raggedright\arraybackslash}X",
                "Variables flagged in the Adult audit. " + source("q1_audit_variables"), "tab:q1-audit-flags",
                size=r"\footnotesize", x=True)

    s = read("q1_split_sizes")
    rows = [[esc(r.partition), integer(r.n), num(r.fraction_of_total), integer(r.n_pos_gt50K), integer(r.n_neg_le50K),
             num(r.pos_rate), num(r.abs_dev_from_full_pp)] for _, r in s.iterrows()]
    write_table("q1_split_sizes", ["Partition", "$n$", "Fraction", "$n_{>50K}$", "$n_{\\leq 50K}$", "Positive rate",
                                   "$|\\Delta|$ vs full (pp)"], rows, "lrrrrrr",
                "Adult partition sizes and class proportions (stratified split, seed \\SplitSeed). "
                + source("q1_split_sizes"), "tab:q1-split-sizes")

    c = read("q1_split_comparison")
    full_n = int(s.loc[s.partition == "full", "n"].iloc[0])
    rows, prev = [], None
    for _, r in c.iterrows():
        if prev is not None and r.sample_size != prev:
            rows.append("MIDRULE")
        prev = r.sample_size
        n_lab = f"{integer(r.sample_size)}" + (" (full)" if int(r.sample_size) == full_n else "")
        rows.append([n_lab, esc(r.method), esc(r.partition), integer(r.n_seeds), pm(r.mean_abs_dev_pp, r.std_abs_dev_pp),
                     num(r.median_abs_dev_pp), num(r.p95_abs_dev_pp), num(r.max_abs_dev_pp)])
    write_table("q1_split_comparison",
                ["Sample size", "Sampling", "Partition", "Seeds", "Mean $\\pm$ SD", "Median", "P95", "Max"], rows,
                "rllrrrrr",
                "Absolute deviation (percentage points) of the partition positive rate from the positive rate of the "
                "sampled data, stratified vs.\\ ordinary random 60/20/20 splits over seeds. " + source("q1_split_comparison"),
                "tab:q1-split-comparison", size=r"\footnotesize")

    o = read("q1_split_overlap")
    rows = [[esc(r.partition), esc(r.compared_with), integer(r.n_rows), integer(r.rows_with_identical_feature_vector),
             num(r.pct, 3)] for _, r in o.iterrows()]
    write_table("q1_split_overlap", ["Partition", "Compared with", "Rows", "Rows with identical feature vector", "\\%"],
                rows, "llrrr", "Rows of a partition whose model-feature vector also occurs in another partition. "
                + source("q1_split_overlap"), "tab:q1-split-overlap")

    p = read("q1_preprocessing_steps")
    rows = [[esc(r.column_group), esc(str(r.columns).replace(";", ", ")), esc(r.variant), esc(r.steps),
             esc(r.parameters_learned_from)] for _, r in p.iterrows()]
    write_table("q1_preprocessing_steps", ["Group", "Columns", "Variant", "Steps", "Fitted on"], rows,
                r">{\raggedright\arraybackslash}p{1.4cm}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{1.6cm}>{\raggedright\arraybackslash}p{5.0cm}>{\raggedright\arraybackslash}p{1.9cm}",
                "Preprocessing steps of the shared \\texttt{ColumnTransformer}. " + source("q1_preprocessing_steps"),
                "tab:q1-preprocessing", size=r"\scriptsize", x=True)

    ps = read("q1_preprocessing_summary")
    items = [("Fitted on", "fitted_on", "txt"), ("Input columns", "n_input_columns", "int"),
             ("Numeric inputs", "n_numeric_inputs", "int"), ("Categorical inputs", "n_categorical_inputs", "int"),
             ("Output features", "n_output_features", "int"), ("One-hot features", "n_onehot_features", "int"),
             ("Train: max $|$mean$|$ of numeric outputs", "train_numeric_max_abs_mean", "f4"),
             ("Train: mean SD of numeric outputs", "train_numeric_mean_std", "f4"),
             ("Validation: max $|$mean$|$ of numeric outputs", "val_numeric_max_abs_mean", "f4"),
             ("Validation cells with unseen category", "val_cells_with_unseen_category", "int"),
             ("Any NaN after transform", "any_nan_after_transform", "txt")]
    rows = []
    for lab, col, kind in items:
        vals = []
        for _, r in ps.iterrows():
            v = r[col]
            vals.append(integer(v) if kind == "int" else (f"{float(v):.4g}" if kind == "f4" else esc(v)))
        rows.append([lab] + vals)
    write_table("q1_preprocessing_summary", ["Item"] + [esc(v) for v in ps.variant], rows, "lrr",
                "Output of the preprocessing pipelines fitted on the training partition. "
                + source("q1_preprocessing_summary"), "tab:q1-preprocessing-summary", size=r"\footnotesize")
    macro("NOutputFeatures", integer(ps.n_output_features.iloc[0]))
    macro("NOneHot", integer(ps.n_onehot_features.iloc[0]))

    mf = read("q1_model_family_variants")
    rows = [[esc(r.model_family), esc(r.preprocessing_variant)] for _, r in mf.iterrows()]
    write_table("q1_model_family_variants", ["Model family", "Preprocessing variant"], rows, "lX",
                "Preprocessing variant used by each model family. " + source("q1_model_family_variants"),
                "tab:q1-model-families", x=True)

    lk = read("q1_leakage_cv_summary")
    rows = [[esc(r.method_id), esc(r.label), esc(r.description), pm(r.roc_auc_mean, r.roc_auc_std),
             pm(r.f1_macro_mean, r.f1_macro_std), num(r.accuracy_mean), num(r.roc_auc_diff_vs_ref_mean),
             num(r.f1_macro_diff_vs_ref_mean), esc(r.reference_valid_method)] for _, r in lk.iterrows()]
    write_table("q1_leakage",
                ["ID", "Label", "Procedure", "ROC-AUC", "Macro-F1", "Accuracy", "$\\Delta$AUC", "$\\Delta$F1", "Ref."],
                rows, r"l>{\raggedright\arraybackslash}p{1.9cm}>{\raggedright\arraybackslash}Xrrrrrc",
                "Controlled leakage demonstration: " + integer(lk.n_folds.iloc[0]) + "-fold CV on the training "
                "partition (" + integer(lk.cv_rows.iloc[0]) + " rows, identical folds for all procedures); mean $\\pm$ "
                "SD over folds; $\\Delta$ = difference of the fold means to the valid reference procedure (Ref.). "
                "Procedures labelled INVALID are used only for this demonstration. " + source("q1_leakage_cv_summary"),
                "tab:q1-leakage", size=r"\scriptsize", x=True)

    from src.q1_leakage import K_BEST, KEY_COLS, PROXY_FLIP_RATE
    from src.q1_split import COMPARISON_SEEDS, SAMPLE_SIZES
    macro("KBest", str(K_BEST))
    macro("LeakKeyCols", esc(", ".join(KEY_COLS)))
    macro("ProxyFlipPct", str(int(round(PROXY_FLIP_RATE * 100))))
    macro("NComparisonSeeds", str(len(COMPARISON_SEEDS)))
    macro("ComparisonSeedRange", f"{min(COMPARISON_SEEDS)}--{max(COMPARISON_SEEDS)}")
    macro("ComparisonSizes", ", ".join(integer(v) for v in SAMPLE_SIZES if v is not None))


# ------------------------------------------------------------------ Q3 audit
def q3_audit_tables() -> None:
    s = read("q3_split_sizes")
    rows = [[esc(r.partition), integer(r.n), num(r.fraction, 2), num(r.target_mean), num(r.target_std),
             num(r.target_median), integer(r.n_at_cap), pct(r.pct_at_cap, 3)] for _, r in s.iterrows()]
    write_table("q3_split_sizes", ["Partition", "$n$", "Fraction", "Mean", "SD", "Median", "$n$ at cap", "\\% at cap"],
                rows, "lrrrrrrr",
                "California Housing partitions and target statistics (unit \\QThreeUnit; test statistics are not "
                "computed). " + source("q3_split_sizes"), "tab:q3-split-sizes")

    a = read("q3_audit")
    keep = a[a.section.isin(["dataset", "duplicates", "target_distribution", "target_cap", "feature_cap"])]
    rows = []
    for _, r in keep.iterrows():
        try:
            v = float(r.value)
            val = integer(v) if v.is_integer() and abs(v) >= 1 and "cap_value" not in r.metric else num(v)
        except ValueError:
            val = esc(r.value)
        rows.append([esc(r.scope), esc(r.section), esc(r.variable), esc(r.metric), val])
    rows.append("MIDRULE")
    miss = a[(a.section == "missing") & (a.metric == "n_missing")]
    rows.append(["full", "missing", f"all {len(miss)} columns", esc("n_missing (sum)"),
                 integer(pd.to_numeric(miss.value).sum())])
    write_table("q3_audit_summary", ["Scope", "Section", "Variable", "Metric", "Value"], rows, "llllr",
                "California Housing audit: size, duplicates, missing values, target distribution and capped values. "
                + source("q3_audit"), "tab:q3-audit", size=r"\footnotesize")

    v = read("q3_vif_train")
    rows = [[esc(r.feature), num(r.r2_on_other_features), num(r.vif, 3)] for _, r in v.iterrows()]
    write_table("q3_vif", ["Feature", "$R^2$ on other features", "VIF"], rows, "lrr",
                "Variance inflation factors on the training partition. " + source("q3_vif_train"), "tab:q3-vif")


# ------------------------------------------------------------------ section 4: grids, seeds
def grids_and_seeds() -> None:
    g = read("q2_grids")
    rows = [[esc(ADULT_LABELS.get(r.model, r.model)), esc(r.representation), esc(r.parameter), esc(r["values"])]
            for _, r in g.iterrows()]
    write_table("q2_grids", ["Model", "Representation", "Parameter", "Values"], rows,
                r"llp{3.6cm}>{\raggedright\arraybackslash}X",
                "Q2 search spaces (selection by mean CV macro-F1, " + "\\CVFolds{} folds). " + source("q2_grids"),
                "tab:q2-grids", size=r"\footnotesize", x=True)

    g = read("q3_grids")
    rows = [[esc(Q3_LABELS.get(r.model, r.model)), esc(r.parameter), esc(r["values"])] for _, r in g.iterrows()]
    write_table("q3_grids", ["Model", "Parameter", "Values"], rows, r"ll>{\raggedright\arraybackslash}X",
                "Q3 search spaces (selection by mean CV RMSE). " + source("q3_grids"), "tab:q3-grids",
                size=r"\footnotesize", x=True)

    g = read("q4_grids")
    rows = [[esc(ADULT_LABELS.get(r.model, r.model)), esc(r.parameter), esc(r["values"])] for _, r in g.iterrows()]
    write_table("q4_grids", ["Model", "Parameter", "Values"], rows, r"ll>{\raggedright\arraybackslash}X",
                "Q4 search spaces (selection by mean CV macro-F1 at threshold 0.5). " + source("q4_grids"),
                "tab:q4-grids", size=r"\footnotesize", x=True)

    e = read("q4_grid_edges")

    def yn(b):
        return "yes" if bool(b) else "no"
    rows = [[esc(ADULT_LABELS[r.model]), esc(r.parameter), esc(r.grid), esc("None" if is_missing(r.best) else r.best),
             yn(r.at_grid_edge), yn(r.natural_boundary), num(r.cv_gain_last_quarter_of_stages, 5),
             yn(r.needs_extension)] for _, r in e.iterrows()]
    write_table("q4_grid_edges", ["Model", "Parameter", "Grid", "Best", "Edge", "Nat.", "Gain", "Ext."], rows,
                r">{\raggedright\arraybackslash}p{1.9cm}>{\raggedright\arraybackslash}p{2.1cm}"
                r">{\raggedright\arraybackslash}X lcccc",
                "Grid-edge check of the selected Q4 hyperparameters. Edge: selected value on the grid edge; Nat.: "
                "natural boundary; Gain: CV macro-F1 gain over the last quarter of boosting stages (plateau "
                "tolerance \\PlateauTol); Ext.: grid extension needed. " + source("q4_grid_edges"),
                "tab:q4-grid-edges", size=r"\scriptsize", x=True)

    from src.q1_split import COMPARISON_SEEDS
    from src.q5_robustness import SEEDS as ROB_SEEDS
    a_split = jload(DATA_DIR / "splits.json")
    c_split = jload(DATA_DIR / "splits_q3.json")
    boot = read("q5_bootstrap_ci")
    diri = read("q5_mcda_dirichlet_winrates")
    tb = read("q5_test_bootstrap_ci_selected")
    rows = [
        ["Global seed", tt("src/config.py") + " (SEED)", str(SEED)],
        ["Adult train/validation/test split", tt("data/splits.json"), str(a_split["seed"])],
        ["Adult CV folds", tt("data/cv_folds_train.json"), esc(jload(DATA_DIR / "cv_folds_train.json")["method"])],
        ["California Housing split", tt("data/splits_q3.json"), str(c_split["seed"])],
        ["California Housing CV folds", tt("data/cv_folds_q3_train.json"),
         esc(jload(DATA_DIR / "cv_folds_q3_train.json")["method"])],
        ["Q1b sampling comparison", tt("src/q1_split.py"), f"{min(COMPARISON_SEEDS)}--{max(COMPARISON_SEEDS)}"],
        ["Model random\\_state (DT, RF, AdaBoost, GB)", tt("q4_grids.csv"), str(SEED)],
        ["Q4e permutation importance", tt("src/q4_compare.py"), str(SEED)],
        ["Q5b perturbation seeds", tt("src/q5_robustness.py"), ", ".join(str(v) for v in ROB_SEEDS)],
        ["Q5c paired bootstrap", tt("q5_bootstrap_ci.csv"), ", ".join(str(v) for v in sorted(boot.seed.unique()))],
        ["Q5d Dirichlet weight vectors", tt("q5_mcda_dirichlet_winrates.csv"), ", ".join(str(v) for v in sorted(diri.seed.unique()))],
        ["Q5e test bootstrap (selected model)", tt("q5_test_bootstrap_ci_selected.csv"), ", ".join(str(v) for v in sorted(tb.seed.unique()))],
    ]
    write_table("seeds", ["Use", "Recorded in", "Seed / setting"], rows,
                r">{\raggedright\arraybackslash}p{4.6cm}>{\raggedright\arraybackslash}p{4.4cm}"
                r">{\raggedright\arraybackslash}X",
                "Random seeds.", "tab:seeds", size=r"\footnotesize", x=True)


# ------------------------------------------------------------------ section 5: Q2 results
def q2_tables() -> None:
    b = read("q2_best_params")
    rows = [[esc(ADULT_LABELS[r.model]), params(r.best_params), integer(r.n_candidates),
             pm(r.cv_f1_macro_mean, r.cv_f1_macro_std), pm(r.cv_accuracy_mean, r.cv_accuracy_std),
             num(r.cv_roc_auc_mean), num(r.cv_average_precision_mean)] for _, r in b.iterrows()]
    write_table("q2_best_params", ["Model", "Selected parameters", "Cand.", "CV macro-F1", "CV accuracy", "CV ROC-AUC",
                                   "CV AP"], rows, r"l>{\raggedright\arraybackslash}p{4.2cm}rrrrr",
                "Q2 tuning results (mean $\\pm$ SD over the \\CVFolds{} fixed folds). " + source("q2_best_params"),
                "tab:q2-best", size=r"\footnotesize")

    nb = read("q2_nb_representation")
    rows = [[esc(r.representation), esc(f"var_smoothing={r.var_smoothing:g}" if not is_missing(r.var_smoothing)
                                         else f"alpha={r.alpha:g}, n_bins={int(r.n_bins)}"),
             pm(r.mean_f1_macro, r.std_f1_macro), num(r.mean_roc_auc), "yes" if r.selected else "no"]
            for _, r in nb.iterrows()]
    write_table("q2_nb_representation", ["Representation", "Best parameters", "CV macro-F1", "CV ROC-AUC", "Selected"],
                rows, "llrrc", "Naive Bayes representation comparison (best configuration per representation). "
                + source("q2_nb_representation"), "tab:q2-nb")

    v = read("q2_val_metrics")
    rows = [[esc(ADULT_LABELS[r.model]), num(r.val_accuracy), num(r.val_macro_f1), num(r.val_balanced_accuracy),
             num(r.val_roc_auc), num(r.val_pr_auc), integer(r.val_tn), integer(r.val_fp), integer(r.val_fn),
             integer(r.val_tp)] for _, r in v.iterrows()]
    write_table("q2_val_metrics", ["Model", "Accuracy", "Macro-F1", "Bal. acc.", "ROC-AUC", "PR-AUC", "TN", "FP", "FN",
                                   "TP"], rows, "lrrrrrrrrr",
                "Q2 validation metrics at threshold 0.5 (positive class $>$50K). " + source("q2_val_metrics"),
                "tab:q2-val", size=r"\footnotesize")

    o = read("q2_oof_metrics")
    rows = [[esc(ADULT_LABELS[r.model]), num(r.accuracy), num(r.macro_f1), num(r.balanced_accuracy), num(r.roc_auc),
             num(r.pr_auc), integer(r.tn), integer(r.fp), integer(r.fn), integer(r.tp)] for _, r in o.iterrows()]
    write_table("q2_oof_metrics", ["Model", "Accuracy", "Macro-F1", "Bal. acc.", "ROC-AUC", "PR-AUC", "TN", "FP", "FN",
                                   "TP"], rows, "lrrrrrrrrr",
                "Q2 pooled out-of-fold metrics on the training partition (threshold 0.5). " + source("q2_oof_metrics"),
                "tab:q2-oof", size=r"\footnotesize")

    pc = read("q2_val_per_class")
    rows, prev = [], None
    for _, r in pc.iterrows():
        if prev is not None and r.model != prev:
            rows.append("MIDRULE")
        rows.append([esc(ADULT_LABELS[r.model]) if r.model != prev else "", esc(r["class"]), num(r.precision),
                     num(r.recall), num(r.f1), integer(r.support), integer(r.n_errors), num(r.error_rate)])
        prev = r.model
    write_table("q2_val_per_class", ["Model", "Class", "Precision", "Recall", "F1", "Support", "Errors", "Error rate"],
                rows, "llrrrrrr", "Q2 per-class validation metrics. " + source("q2_val_per_class"),
                "tab:q2-per-class", size=r"\footnotesize")

    sel = read("q2_selection")
    chosen = sel[sel.selected].iloc[0]
    macro("QTwoSelected", esc(ADULT_LABELS[chosen.model]))
    macro("QTwoRule", esc(chosen.rule))


def q2_error_tables() -> None:
    im = read("q2_imbalance_summary")
    rows, prev = [], None
    for _, r in im.iterrows():
        if prev is not None and r.model != prev:
            rows.append("MIDRULE")
        rows.append([esc(ADULT_LABELS[r.model]) if r.model != prev else "", esc(r.variant_label),
                     "OOF" if r.split == "oof_train" else "val", num(r.threshold, 2), num(r.accuracy), num(r.macro_f1),
                     num(r.balanced_accuracy), num(r.fpr), num(r.fnr), num(r.pred_positive_rate)])
        prev = r.model
    write_table("q2_imbalance", ["Model", "Variant", "Split", "Thr.", "Accuracy", "Macro-F1", "Bal. acc.", "FPR",
                                 "FNR", "Pred. pos."], rows,
                r"l>{\raggedright\arraybackslash}p{4.2cm}lrrrrrrr",
                "Q2d class-imbalance interventions on training OOF and validation predictions (FNR = error rate of "
                "the $>$50K class, FPR = error rate of the $\\leq$50K class). " + source("q2_imbalance_summary"),
                "tab:q2-imbalance", size=r"\scriptsize")

    th = read("q2_thresholds")
    rows = [[esc(ADULT_LABELS[r.model]), esc(r.threshold_source), num(r.selected_threshold, 2),
             num(r.oof_macro_f1_at_selected), num(r["oof_macro_f1_at_0.5"])]
            for _, r in th.iterrows()]
    write_table("q2_thresholds", ["Model", "Threshold source", "Threshold", "OOF macro-F1 (thr.)", "OOF macro-F1 (0.5)"],
                rows, "llrrr", "Q2d decision thresholds selected on training OOF probabilities. " + source("q2_thresholds"),
                "tab:q2-thresholds", size=r"\footnotesize")

    es = read("q2_error_summary").iloc[0]
    items = [("Model", esc(ADULT_LABELS[es.model])), ("Threshold", num(es.threshold, 2)),
             ("Validation rows", integer(es.n_val)), ("Misclassified", integer(es.n_misclassified)),
             ("False positives", integer(es.fp)), ("False negatives", integer(es.fn)), ("FPR", num(es.fpr)),
             ("FNR", num(es.fnr)),
             ("Errors with $|P - 0.5| \\leq 0.1$", integer(es["n_errors_proba_within_0.1_of_threshold"])),
             ("Errors with $|P - 0.5| > 0.4$", integer(es["n_errors_proba_beyond_0.4_of_threshold"])),
             ("FN with capital-gain $=$ 99999", integer(es.fn_with_capital_gain_99999))]
    write_table("q2_error_summary", ["Item", "Value"], [[a, b] for a, b in items], "lr",
                "Q2e validation error summary of the selected Q2 model. " + source("q2_error_summary"),
                "tab:q2-error-summary")

    mis = read("q2_misclassified_val")
    picks = []
    for et in sorted(mis.error_type.unique()):
        picks.append(mis[mis.error_type == et].sort_values("distance_from_threshold", ascending=False)
                     .head(N_ERRORS_PER_TYPE))
    sel = pd.concat(picks)
    rows = [[integer(r.val_row), esc(r.error_type), num(r.proba_gt50K, 3), integer(r.age), integer(r["education-num"]),
             esc(r["marital-status"]), esc(r.occupation), esc(r.relationship), esc(r.sex), integer(r["hours-per-week"]),
             integer(r["capital-gain"]), integer(r["capital-loss"])] for _, r in sel.iterrows()]
    write_table("q2_misclassified_examples",
                ["Val. row", "Type", "$P(>50K)$", "Age", "Edu.", "Marital status", "Occupation", "Relationship", "Sex",
                 "Hours", "Cap. gain", "Cap. loss"], rows, "rlrrrllllrrr",
                f"Misclassified validation examples of the selected Q2 model: for each error type the "
                f"{N_ERRORS_PER_TYPE} rows with the largest $|P(>50K) - 0.5|$ "
                f"(all {integer(len(mis))} misclassified rows are listed in the source file). "
                + source("q2_misclassified_val"), "tab:q2-misclassified", size=r"\scriptsize")
    macro("NMisclassified", integer(len(mis)))
    macro("NErrorsPerType", str(N_ERRORS_PER_TYPE))


# ------------------------------------------------------------------ Q3 results
def q3_tables() -> None:
    m = read("q3_metrics")
    rows = [[esc(Q3_LABELS[r.model]), params(r.best_params), integer(r.n_candidates), num(r.tuning_wall_time_s, 2)]
            for _, r in m.iterrows()]
    write_table("q3_best_params", ["Model", "Selected parameters", "Candidates", "Tuning time (s)"], rows,
                r"l>{\raggedright\arraybackslash}Xrr",
                "Q3 selected hyperparameters (lowest mean CV RMSE). " + source("q3_metrics"), "tab:q3-best",
                size=r"\footnotesize", x=True)
    rows = [[esc(Q3_LABELS[r.model]), num(r.train_mae), num(r.train_rmse), pm(r.cv_rmse_mean, r.cv_rmse_std),
             pm(r.cv_mae_mean, r.cv_mae_std), pm(r.cv_r2_mean, r.cv_r2_std), num(r.val_mae), num(r.val_rmse),
             num(r.val_r2), "yes" if r.selected else "no"] for _, r in m.iterrows()]
    write_table("q3_metrics", ["Model", "Train MAE", "Train RMSE", "CV RMSE", "CV MAE", "CV $R^2$", "Val MAE",
                               "Val RMSE", "Val $R^2$", "Sel."], rows, "lrrrrrrrrc",
                "Q3 regression results (MAE and RMSE in \\QThreeUnit; CV mean $\\pm$ SD over \\CVFolds{} folds). "
                + source("q3_metrics"), "tab:q3-metrics", size=r"\scriptsize")

    c = read("q3_complexity_polynomial")
    rows = [[esc(r.model), integer(r.degree), integer(r.n_features), num(r.train_fold_rmse_mean),
             pm(r.cv_rmse_mean, r.cv_rmse_std), num(r.cv_rmse_median), num(r.cv_rmse_max), num(r.val_rmse)]
            for _, r in c.sort_values(["model", "degree"]).iterrows()]
    write_table("q3_complexity_polynomial", ["Model", "Degree", "Features", "Train-fold RMSE", "CV RMSE",
                                             "CV median", "CV max", "Val RMSE"], rows, "lrrrrrrr",
                "Polynomial-degree complexity study (RMSE in \\QThreeUnit). " + source("q3_complexity_polynomial"),
                "tab:q3-poly", size=r"\footnotesize")

    d = read("q3_complexity_tree_depth")
    rows = [[integer(r.max_depth), num(r.train_fold_rmse_mean), pm(r.cv_rmse_mean, r.cv_rmse_std), num(r.val_rmse)]
            for _, r in d.iterrows()]
    write_table("q3_complexity_tree_depth", ["max\\_depth", "Train-fold RMSE", "CV RMSE", "Val RMSE"], rows, "rrrr",
                "Decision-tree depth complexity study (RMSE in \\QThreeUnit). " + source("q3_complexity_tree_depth"),
                "tab:q3-depth", size=r"\footnotesize")

    co = read("q3_coefficients")
    alphas = co.groupby("model").alpha.first()
    piv = co.pivot(index="feature", columns="model", values="coef_standardized")
    order = [f for f in co.feature.unique() if not f.startswith("(")]
    rows = [[esc(f)] + [num(piv.loc[f, mo]) for mo in ["ols", "ridge", "lasso"]] for f in order]
    nz = co[~co.feature.str.startswith("(")].groupby("model").is_zero.sum()
    rows.append("MIDRULE")
    rows.append(["Zero coefficients"] + [integer(nz[mo]) for mo in ["ols", "ridge", "lasso"]])
    write_table("q3_coefficients", ["Feature", "OLS", f"Ridge ($\\alpha$={alphas['ridge']:.4g})",
                                    f"Lasso ($\\alpha$={alphas['lasso']:.4g})"], rows, "lrrr",
                "Standardised coefficients of the frozen linear models. " + source("q3_coefficients"), "tab:q3-coef")

    cp = read("q3_correlated_pairs")
    rows = [[esc(r.pair), esc(r.feature), num(r.pearson_train), num(r.spearman_train), num(r.vif_train, 3),
             num(r.ols_coef_standardized), num(r.ridge_coef_standardized), num(r.lasso_coef_standardized)]
            for _, r in cp.iterrows()]
    write_table("q3_correlated_pairs", ["Pair", "Feature", "Pearson", "Spearman", "VIF", "OLS", "Ridge", "Lasso"], rows,
                "llrrrrrr", "Highly correlated predictor pairs (training partition) and their standardised "
                "coefficients. " + source("q3_correlated_pairs"), "tab:q3-pairs", size=r"\footnotesize")

    top = read("q3_top_residuals_val")
    cfg = jload(MODELS_DIR / "q3_final_config.json")
    sel = cfg["selected_model"]
    t = top[top.model == sel].sort_values("rank").head(N_TOP_RESIDUALS)
    rows = [[integer(r["rank"]), integer(r.val_row), num(r.y_true, 3), num(r.y_pred, 3), num(r.residual, 3),
             num(r.MedInc, 3), integer(r.HouseAge), num(r.AveRooms, 2), num(r.AveOccup, 2), integer(r.Population),
             num(r.Latitude, 2), num(r.Longitude, 2), "yes" if r.y_true_at_cap else "no"] for _, r in t.iterrows()]
    write_table("q3_top_residuals", ["Rank", "Val. row", "$y$", "$\\hat y$", "$y-\\hat y$", "MedInc", "HouseAge",
                                     "AveRooms", "AveOccup", "Pop.", "Lat.", "Long.", "At cap"], rows,
                "rrrrrrrrrrrrc",
                f"The {N_TOP_RESIDUALS} largest absolute validation residuals of the selected Q3 model "
                f"({esc(Q3_LABELS[sel])}; $y$ in \\QThreeUnit). " + source("q3_top_residuals_val"),
                "tab:q3-top-residuals", size=r"\scriptsize")

    rc = read("q3_residuals_by_cap")
    rows, prev = [], None
    for _, r in rc.iterrows():
        if prev is not None and r.model != prev:
            rows.append("MIDRULE")
        rows.append([esc(Q3_LABELS[r.model]) if r.model != prev else "", esc(r.group), integer(r.n),
                     num(r.mean_residual), num(r.median_residual), num(r.mae), num(r.rmse)])
        prev = r.model
    write_table("q3_residuals_by_cap", ["Model", "Group", "$n$", "Mean resid.", "Median resid.", "MAE", "RMSE"], rows,
                "llrrrrr", "Validation residuals ($y - \\hat y$, \\QThreeUnit) for rows at and below the target cap. "
                + source("q3_residuals_by_cap"), "tab:q3-cap", size=r"\footnotesize")

    tm = read("q3_test_metrics")
    rows = [[esc(Q3_LABELS[r.model]), params(r.frozen_params), num(r.cv_rmse_mean_at_freeze), num(r.test_mae),
             num(r.test_rmse), num(r.test_r2), "yes" if r.selected_by_cv_rule else "no"] for _, r in tm.iterrows()]
    write_table("q3_test_metrics", ["Model", "Frozen parameters", "CV RMSE (freeze)", "Test MAE", "Test RMSE",
                                    "Test $R^2$", "Selected"], rows, r"l>{\raggedright\arraybackslash}Xrrrrc",
                "Q3 single test-set evaluation of all frozen models (MAE and RMSE in \\QThreeUnit). "
                + source("q3_test_metrics"), "tab:q3-test", size=r"\scriptsize", x=True)

    log = jload(MODELS_DIR / "q3_test_evaluation_log.json")
    macro("QThreeSelected", esc(Q3_LABELS[sel]))
    macro("QThreeRule", esc(cfg["selection_rule"]))
    macro("QThreeFrozen", esc(utc(cfg["frozen_utc"])))
    macro("QThreeTested", esc(utc(log["evaluated_utc"])))
    macro("QThreeNTest", integer(log["n_test"]))


# ------------------------------------------------------------------ Q4 results
def q4_tables() -> None:
    b = read("q4_best_params")
    rows = [[esc(ADULT_LABELS[r.model]), params(r.best_params), integer(r.n_candidates),
             pm(r.cv_f1_macro_mean, r.cv_f1_macro_std), pm(r.cv_accuracy_mean, r.cv_accuracy_std),
             num(r.tuning_wall_time_s, 1)] for _, r in b.iterrows()]
    write_table("q4_best_params", ["Model", "Selected parameters", "Cand.", "CV macro-F1", "CV accuracy",
                                   "Tuning time (s)"], rows, r"l>{\raggedright\arraybackslash}Xrrrr",
                "Q4 tuning results (mean $\\pm$ SD over the \\CVFolds{} fixed folds, threshold 0.5). "
                + source("q4_best_params"), "tab:q4-best", size=r"\footnotesize", x=True)

    tc = read("q4_tree_criterion")
    rows = [[esc(r.criterion), esc("None" if is_missing(r.max_depth) else integer(r.max_depth)),
             integer(r.min_samples_leaf), f"{r.ccp_alpha:g}", pm(r.cv_f1_macro_mean, r.cv_f1_macro_std),
             pm(r.cv_accuracy_mean, r.cv_accuracy_std), integer(r.rank_f1_macro)] for _, r in tc.iterrows()]
    write_table("q4_tree_criterion", ["Criterion", "max\\_depth", "min\\_samples\\_leaf", "ccp\\_alpha", "CV macro-F1",
                                      "CV accuracy", "Rank"], rows, "lrrrrrr",
                "Best decision-tree configuration per split criterion (rank among all grid candidates). "
                + source("q4_tree_criterion"), "tab:q4-criterion", size=r"\footnotesize")

    ts = read("q4_tree_depth3_summary")
    rows = [[esc(r.split), esc(r.criterion), integer(r.max_depth), integer(r.n_leaves), num(r.accuracy), num(r.macro_f1),
             num(r.balanced_accuracy), num(r.roc_auc), num(r.pr_auc)] for _, r in ts.iterrows()]
    write_table("q4_tree_depth3_summary", ["Split", "Criterion", "Depth", "Leaves", "Accuracy", "Macro-F1", "Bal. acc.",
                                           "ROC-AUC", "PR-AUC"], rows, "llrrrrrrr",
                "Depth-3 illustration tree. " + source("q4_tree_depth3_summary"), "tab:q4-depth3-summary",
                size=r"\footnotesize")

    lv = read("q4_tree_depth3_leaves")
    rows = [[integer(r.leaf_id), esc(r.rule), integer(r.n_train), num(r.train_share_gt50K), esc(r["predicted_class_at_0.5"]),
             integer(r.n_val), num(r.val_share_gt50K), num(r.val_accuracy_in_leaf)] for _, r in lv.iterrows()]
    write_table("q4_tree_depth3_leaves", ["Leaf", "Decision path", "$n_{train}$", "Train share $>$50K", "Prediction",
                                          "$n_{val}$", "Val share $>$50K", "Val acc."], rows,
                r"r>{\raggedright\arraybackslash}Xrrlrrr",
                "Decision paths (leaves) of the depth-3 tree. " + source("q4_tree_depth3_leaves"), "tab:q4-leaves",
                size=r"\scriptsize", x=True)

    fs = read("q4_forest_sweeps")
    rows, prev = [], None
    for _, r in fs.iterrows():
        if prev is not None and r.sweep != prev:
            rows.append("MIDRULE")
        val = "None" if is_missing(r.value) else r.value
        t = r.incremental_fit_time_s if not is_missing(r.incremental_fit_time_s) else r.fit_time_s
        rows.append([esc(r.sweep) if r.sweep != prev else "", esc(val), num(r.train_f1_macro), num(r.oob_f1_macro),
                     num(r.oob_accuracy), integer(r.oob_rows_used), num(r.val_f1_macro), num(t, 2)])
        prev = r.sweep
    fixed = params(ast.literal_eval(fs.fixed_params.iloc[0]))  # stored as a Python dict literal
    write_table("q4_forest_sweeps", ["Sweep", "Value", "Train F1", "OOB F1", "OOB acc.", "OOB rows", "Val F1",
                                     "Fit time (s)"], rows, "llrrrrrr",
                "Random Forest one-at-a-time sweeps (macro-F1 at 0.5) around the selected forest (" + fixed
                + "); fit time of the n\\_estimators sweep is incremental (warm start). " + source("q4_forest_sweeps"),
                "tab:q4-forest-sweeps", size=r"\footnotesize")

    tcorr = read("q4_forest_tree_correlation")
    rows = [[esc(r.max_features), integer(r.features_per_split), integer(r.n_trees), num(r.mean_pairwise_corr),
             pm(r.mean_single_tree_val_f1, r.std_single_tree_val_f1), num(r.ensemble_val_f1), num(r.oob_f1_macro),
             num(r.fit_time_s, 2)] for _, r in tcorr.iterrows()]
    write_table("q4_forest_tree_correlation", ["max\\_features", "Features/split", "Trees", "Mean pairwise corr.",
                                               "Single-tree val F1", "Ensemble val F1", "OOB F1", "Fit time (s)"],
                rows, "lrrrrrrr",
                "Mean pairwise correlation of the trees' validation $P(>50K)$ and single-tree vs.\\ ensemble "
                "validation macro-F1. " + source("q4_forest_tree_correlation"), "tab:q4-tree-corr",
                size=r"\footnotesize")

    mc = read("q4_model_comparison")
    rows = [[esc(r.label), pm(r.cv_macro_f1_mean, r.cv_macro_f1_std), num(r.oof_macro_f1), num(r.val_accuracy),
             num(r.val_macro_f1), num(r.val_roc_auc), num(r.val_pr_auc), num(r.train_time_s_single_core, 3),
             num(r.val_inference_time_s, 3)] for _, r in mc.iterrows()]
    write_table("q4_model_comparison", ["Model", "CV macro-F1", "OOF F1", "Val acc.", "Val F1", "Val ROC-AUC",
                                        "Val PR-AUC", "Train (s)", "Infer. (s)"], rows, "lrrrrrrrr",
                "Q4e comparison (threshold 0.5). Training time: refit of a clone on the full training partition "
                "with one core; inference time: median of 3 \\texttt{predict\\_proba} calls on the validation "
                "partition. " + source("q4_model_comparison"), "tab:q4-comparison", size=r"\footnotesize")

    fi = read("q4_feature_importance")
    feats = list(dict.fromkeys(fi.feature))
    models = list(dict.fromkeys(fi.model))
    perm = fi.pivot(index="feature", columns="model", values="perm_importance_mean")
    psd = fi.pivot(index="feature", columns="model", values="perm_importance_std")
    rows = [[esc(f)] + [pm(perm.loc[f, m], psd.loc[f, m]) for m in models] for f in feats]
    write_table("q4_permutation_importance", ["Feature"] + [esc(ADULT_LABELS[m]) for m in models], rows,
                "l" + "r" * len(models),
                "Validation permutation importance (mean $\\pm$ SD of the macro-F1 drop over repeats, raw columns). "
                + source("q4_feature_importance"), "tab:q4-perm", size=r"\scriptsize")
    imp = fi.pivot(index="feature", columns="model", values="impurity_importance")
    tmodels = [m for m in models if fi[fi.model == m].impurity_importance.notna().any()]
    rows = [[esc(f)] + [num(imp.loc[f, m]) for m in tmodels] for f in feats]
    write_table("q4_impurity_importance", ["Feature"] + [esc(ADULT_LABELS[m]) for m in tmodels], rows,
                "l" + "r" * len(tmodels),
                "Built-in impurity importance summed over the one-hot columns of each raw column. "
                + source("q4_feature_importance"), "tab:q4-impurity", size=r"\footnotesize")

    ra = read("q4_importance_rank_agreement")
    rows = [[esc(ADULT_LABELS[r.model]), num(r.spearman_rho_impurity_vs_permutation), f"{r.p_value:.2e}",
             esc(r.top3_impurity.replace(";", ", ")), esc(r.top3_permutation.replace(";", ", "))] for _, r in ra.iterrows()]
    write_table("q4_rank_agreement", ["Model", "Spearman $\\rho$", "$p$", "Top-3 impurity", "Top-3 permutation"], rows,
                r"lrr>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X",
                "Rank agreement of impurity and permutation importance. " + source("q4_importance_rank_agreement"),
                "tab:q4-rank", size=r"\footnotesize", x=True)

    gp = read("q4_grouped_permutation")
    rows = [[esc(ADULT_LABELS[r.model]), num(r.baseline_val_f1), pm(r.joint_drop_mean, r.joint_drop_std),
             num(r.single_drop_relationship), num(r.single_drop_sex), num(r["single_drop_marital-status"]),
             num(r.sum_of_single_drops)] for _, r in gp.iterrows()]
    write_table("q4_grouped_permutation", ["Model", "Baseline val F1", "Joint drop", "relationship", "sex",
                                           "marital-status", "Sum of single"], rows, "lrrrrrr",
                "Joint permutation of " + esc(gp.group.iloc[0].replace("+", ", ")) + " vs.\\ single-column drops "
                "(validation macro-F1). " + source("q4_grouped_permutation"), "tab:q4-grouped",
                size=r"\footnotesize")

    ca = read("q4_categorical_association")
    rows = [[esc(r.variable_1), esc(r.variable_2), num(r.cramers_v_train), integer(r.n)] for _, r in ca.iterrows()]
    write_table("q4_categorical_association", ["Variable 1", "Variable 2", "Cram\\'er's V", "$n$"], rows, "llrr",
                "Association between categorical variables (training partition). " + source("q4_categorical_association"),
                "tab:q4-cramer", size=r"\footnotesize")

    pc = read("q4_prediction_checks")
    rows = [[esc(ADULT_LABELS[r.model]), num(r.cv_macro_f1_mean_tuning), num(r.oof_fold_mean_macro_f1),
             f"{r.abs_diff_fold_mean_vs_tuning:.1e}", num(r.oof_pooled_macro_f1), integer(r.oof_rows),
             integer(r.val_rows)] for _, r in pc.iterrows()]
    write_table("q4_prediction_checks", ["Model", "CV F1 (tuning)", "OOF fold mean", "$|\\Delta|$", "OOF pooled",
                                         "OOF rows", "Val rows"], rows, "lrrrrrr",
                "Consistency of the stored out-of-fold predictions with the tuning CV scores. "
                + source("q4_prediction_checks"), "tab:q4-checks", size=r"\footnotesize")

    from src.q4_compare import N_REPEATS
    from src.q4_tune import FOREST_N_ESTIMATORS, GB_FIXED, PLATEAU_TOL
    macro("PermRepeats", str(N_REPEATS))
    macro("ForestTrees", str(FOREST_N_ESTIMATORS))
    macro("GBDepth", str(GB_FIXED["max_depth"]))
    macro("PlateauTol", f"{PLATEAU_TOL:g}")


# ------------------------------------------------------------------ Q5
def q5_tables() -> None:
    cv = read("q5_cv_summary")
    rows = [[esc(ADULT_LABELS[r.model]), esc(r.source), integer(r.n_folds), pm(r.cv_macro_f1_mean, r.cv_macro_f1_sd),
             num(r.cv_macro_f1_sd_ddof1), num(r.cv_macro_f1_min), num(r.cv_macro_f1_max),
             pm(r.cv_accuracy_mean, r.cv_accuracy_sd), num(r.cv_accuracy_sd_ddof1)] for _, r in cv.iterrows()]
    write_table("q5_cv_summary", ["Model", "Source", "Folds", "Macro-F1 mean $\\pm$ SD", "SD (ddof 1)", "Min", "Max",
                                  "Accuracy mean $\\pm$ SD", "SD (ddof 1)"], rows, "llrrrrrrr",
                "Q5a fold-level CV scores of the frozen candidates (fixed folds; SD with ddof 0 as in "
                "\\texttt{GridSearchCV} and with ddof 1). " + source("q5_cv_summary"), "tab:q5-cv",
                size=r"\scriptsize")

    rs = read("q5_robustness_summary")
    mm = read("q5_robustness_mcar_mean").set_index("model")
    for scen, lab, cap in [("mcar", "mcar", "MCAR: share of feature cells set to missing"),
                           ("noise", "noise", "Gaussian noise: noise SD in units of the training SD")]:
        d = rs[rs.scenario == scen]
        sev = sorted(d.severity.unique())
        models = list(dict.fromkeys(d.model))
        rows = []
        for m in models:
            row = [esc(ADULT_LABELS[m])]
            for s in sev:
                r = d[(d.model == m) & (d.severity == s)].iloc[0]
                row.append(pm(r.macro_f1_mean, r.macro_f1_sd))
            if scen == "mcar":
                row.append(num(mm.loc[m, "mcar_mean_macro_f1_rates_0_to_0.5"]))
            rows.append(row)
        header = ["Model"] + [f"{s:g}" for s in sev] + (["Mean (0--0.5)"] if scen == "mcar" else [])
        n_seeds = int(d.n_seeds.iloc[0])
        write_table(f"q5_robustness_{lab}", header, rows, "l" + "r" * (len(header) - 1),
                    f"Q5b validation macro-F1 (mean $\\pm$ SD over {n_seeds} seeds) under {cap}. "
                    + source("q5_robustness_summary", "q5_robustness_mcar_mean"), f"tab:q5-{lab}",
                    size=r"\scriptsize")

    pc = read("q5_robustness_perturbation_check")
    g = pc.groupby(["scenario", "severity"]).agg(frac=("fraction_cells_missing", "mean"),
                                                 age=("mean_abs_change_age", "mean"),
                                                 cg=("mean_abs_change_capital-gain", "mean"), n=("seed", "count"))
    rows = [[esc(sc), f"{sv:g}", integer(r.n), num(r.frac), num(r.age, 3), num(r.cg, 1)] for (sc, sv), r in g.iterrows()]
    write_table("q5_perturbation_check", ["Scenario", "Severity", "Seeds", "Realised missing fraction",
                                          "Mean $|\\Delta|$ age", "Mean $|\\Delta|$ capital-gain"], rows, "lrrrrr",
                "Realised perturbations (mean over seeds). " + source("q5_robustness_perturbation_check"),
                "tab:q5-perturbation", size=r"\footnotesize")

    bt = read("q5_bootstrap_ci")
    rows = [[esc("validation" if r.prediction_set == "validation" else "OOF (train)"), esc(r.label), integer(r.n_examples),
             num(r.macro_f1_base), num(r.macro_f1_other), num(r.observed_difference), num(r.bootstrap_se),
             f"[{num(r.ci95_low)}, {num(r.ci95_high)}]", num(r.share_resamples_diff_le_0)] for _, r in bt.iterrows()]
    write_table("q5_bootstrap_ci", ["Predictions", "Difference", "$n$", "F1 (GB)", "F1 (other)", "Observed", "SE",
                                    "95\\% CI", "Share $\\leq 0$"], rows,
                r"l>{\raggedright\arraybackslash}Xrrrrrrr",
                f"Q5c paired bootstrap of macro-F1 differences (sampling unit: {esc(bt.sampling_unit.iloc[0])}; "
                f"B = {integer(bt.B.iloc[0])}; seed {int(bt.seed.iloc[0])}; {esc(bt.ci_method.iloc[0])} interval). "
                + source("q5_bootstrap_ci"), "tab:q5-bootstrap", size=r"\scriptsize", x=True)
    macro("BootB", integer(bt.B.iloc[0]))
    macro("BootSeed", str(int(bt.seed.iloc[0])))
    macro("BootUnit", esc(bt.sampling_unit.iloc[0]))
    macro("NOOF", integer(bt[bt.prediction_set == "oof"].n_examples.iloc[0]))

    tm = read("q5_timing")
    rows = [[esc(ADULT_LABELS[r.model]), num(r.train_time_s, 3), num(r.val_inference_time_s, 3),
             num(r.val_inference_ms_per_1k_rows, 2), integer(r.n_jobs)] for _, r in tm.iterrows()]
    write_table("q5_timing", ["Model", "Training time (s)", "Val. inference (s)", "ms per 1k rows", "n\\_jobs"], rows,
                "lrrrr", "Q5d single-core training time (refit of a clone on the training partition) and median "
                f"validation inference time over {int(tm.inference_repeats.iloc[0])} calls. " + source("q5_timing"),
                "tab:q5-timing", size=r"\footnotesize")

    w = read("q5_mcda_weights")
    cfg = jload(MODELS_DIR / "q5_final_selection.json")
    rows = [[CRIT_LABELS[r.criterion], num(r.weight, 2), esc(r.direction)] for _, r in w.iterrows()]
    write_table("q5_mcda_weights", ["Criterion", "Weight", "Direction"], rows, "lrl",
                "Q5d criteria and base weights. " + source("q5_mcda_weights"), "tab:q5-weights", size=r"\footnotesize")
    labels = ADULT_LABELS
    order = list(cfg["interpretability_scores"].keys())
    rows = [[esc(labels[m]), str(cfg["interpretability_scores"][m]), str(cfg["implementation_scores"][m])] for m in order]
    write_table("q5_mcda_rubric", ["Model", "Interpretability", "Implementation simplicity"], rows, "lrr",
                "Q5d ordinal scores (1--5, 5 = most interpretable / simplest). " + source("q5_final_selection.json"),
                "tab:q5-rubric", size=r"\footnotesize")

    raw = read("q5_mcda_raw")
    rows = [[esc(r.label), pm(r.cv_macro_f1, r.cv_macro_f1_sd), num(r.mcar_mean_macro_f1), integer(r.interpretability),
             num(r.train_time_s, 3), num(r.inference_time_s, 3), integer(r.implementation)] for _, r in raw.iterrows()]
    write_table("q5_mcda_raw", ["Model", "CV macro-F1", "MCAR mean F1", "Interp.", "Train (s)", "Infer. (s)",
                                "Impl."], rows, "lrrrrrr",
                "Q5d raw criterion values. " + source("q5_mcda_raw"), "tab:q5-raw", size=r"\footnotesize")

    nm = read("q5_mcda_normalized")
    rows = [[esc(r.label), num(r.cv_macro_f1), num(r.mcar_mean_macro_f1), num(r.interpretability), num(r.train_time),
             num(r.inference_time), num(r.implementation), num(r.weighted_score), integer(r["rank"])]
            for _, r in nm.iterrows()]
    write_table("q5_mcda_normalized", ["Model", "CV F1", "MCAR F1", "Interp.", "Train", "Infer.", "Impl.",
                                       "Weighted score", "Rank"], rows, "lrrrrrrrr",
                "Q5d min--max normalised criteria (1 = best among the 7 selectable candidates; times on log10 scale "
                "and inverted) and weighted score with the base weights. " + source("q5_mcda_normalized"),
                "tab:q5-normalized", size=r"\footnotesize")

    se = read("q5_mcda_sensitivity")
    short = {"cv_macro_f1": "CV F1", "mcar_mean_macro_f1": "MCAR F1", "interpretability": "Interp.",
             "train_time": "Train", "inference_time": "Infer.", "implementation": "Impl."}
    rows = []
    for _, r in se.iterrows():
        if r.scenario == "dirichlet summary":
            continue
        ch = short.get(r.changed_criterion, r.changed_criterion) if not is_missing(r.changed_criterion) else "--"
        rows.append([esc(r.scenario), esc(ch), "--" if is_missing(r.factor) else f"{r.factor:g}"]
                    + [num(r[f"w_{c}"], 3) for c in short]
                    + [esc(SHORT_LABELS[r.winner]), esc(SHORT_LABELS[r.runner_up]), num(r.margin)])
    used = sorted({m for m in se.winner} | {m for m in se.runner_up}, key=list(ADULT_LABELS).index)
    abbrev = "; ".join(f"{SHORT_LABELS[m]} = {ADULT_LABELS[m]}" for m in used)
    write_table("q5_mcda_sensitivity", ["Scenario", "Changed", "Factor"] + list(short.values())
                + ["Winner", "Runner-up", "Margin"], rows, "llr" + "r" * 6 + "llr",
                "Q5d weight sensitivity: each weight multiplied by 0.5 or 1.5 and all weights renormalised to sum 1; "
                "performance-only scenario. Columns CV F1 to Impl.\\ are the weights; margin = score difference "
                f"between winner and runner-up ({esc(abbrev)}). " + source("q5_mcda_sensitivity"),
                "tab:q5-sensitivity", size=r"\scriptsize")
    oat = se[se.scenario == "one-at-a-time"]
    macro("OATWins", str(int(oat.winner_equals_base.sum())))
    macro("OATTotal", str(len(oat)))
    perf = se[se.scenario == "performance only"].iloc[0]
    macro("PerfOnlyWinner", esc(ADULT_LABELS[perf.winner]))

    dw = read("q5_mcda_dirichlet_winrates")
    rows = [[esc(r.label), integer(r.wins), num(r.win_rate), num(r.mean_rank, 3)] for _, r in dw.iterrows()]
    write_table("q5_mcda_dirichlet", ["Model", "Wins", "Win rate", "Mean rank"], rows, "lrrr",
                f"Q5d winners over {integer(dw.n_weight_sets.iloc[0])} weight vectors drawn from "
                f"Dirichlet({dw.alpha.iloc[0]:g}) (seed {int(dw.seed.iloc[0])}). " + source("q5_mcda_dirichlet_winrates"),
                "tab:q5-dirichlet", size=r"\footnotesize")
    macro("NDirichlet", integer(dw.n_weight_sets.iloc[0]))
    macro("DirichletAlpha", f"{dw.alpha.iloc[0]:g}")
    top = dw.sort_values("wins", ascending=False).iloc[0]
    macro("DirichletTopModel", esc(top.label))
    macro("DirichletTopRate", num(top.win_rate * 100, 2))

    # freeze, lock and hashes
    log = jload(MODELS_DIR / "q5_test_evaluation_log.json")
    w_txt = ", ".join(f"{CRIT_LABELS[k]} {v:g}" for k, v in cfg["weights"].items())
    items = [("Frozen (UTC)", esc(utc(cfg["frozen_utc"]))), ("Seed", str(cfg["seed"])),
             ("Decision threshold", f"$P(>50K) \\geq {cfg['threshold']:g}$"), ("Selection rule", esc(cfg["selection_rule"])),
             ("Weights", w_txt), ("Selected model", esc(cfg["selected_label"])), ("Note", esc(cfg["note"])),
             ("Test evaluated (UTC)", esc(utc(log["evaluated_utc"]))), ("Test rows", integer(log["n_test"])),
             ("SHA-256 of the freeze file at test time", r"\texttt{\scriptsize " + esc(log["final_selection_sha256"]) + "}"),
             ("Test log note", esc(log["note"]))]
    write_table("q5_freeze", ["Item", "Value"], [[a, b] for a, b in items], r"l>{\raggedright\arraybackslash}X",
                "Q5e frozen selection and test log. " + source("q5_final_selection.json", "q5_test_evaluation_log.json"),
                "tab:q5-freeze", size=r"\footnotesize", x=True)
    macro("QFiveSelected", esc(cfg["selected_label"]))
    macro("QFiveFrozen", esc(utc(cfg["frozen_utc"])))
    macro("QFiveTested", esc(utc(log["evaluated_utc"])))
    macro("QFiveRule", esc(cfg["selection_rule"]))
    macro("Threshold", f"{cfg['threshold']:g}")
    macro("NHashedFiles", str(len(cfg["file_sha256"])))
    macro("NCandidates", str(len(cfg["candidates"])))

    rows = [[tt(c["file"]), r"\texttt{\scriptsize " + c["sha256"] + "}"] for c in cfg["candidates"].values()]
    rows.append("MIDRULE")
    rows += [[tt(f), r"\texttt{\scriptsize " + h + "}"] for f, h in cfg["file_sha256"].items()]
    write_table("q5_hashes", ["File", "SHA-256"], rows, "ll",
                "Files hashed in the Q5 freeze file and verified by \\texttt{src.q5\\_final\\_test} before the test "
                "evaluation. " + source("q5_final_selection.json"), "tab:q5-hashes", size=r"\footnotesize")

    q3 = jload(MODELS_DIR / "q3_final_config.json")
    q3log = jload(MODELS_DIR / "q3_test_evaluation_log.json")
    rows = [[tt(q3["splits_file"]), r"\texttt{\scriptsize " + q3["splits_sha256"] + "}"]]
    rows += [[tt(m["file"]), r"\texttt{\scriptsize " + m["file_sha256"] + "}"] for m in q3["models"].values()]
    rows.append("MIDRULE")
    rows.append([tt("results/models/q3_final_config.json") + " (at test time)",
                 r"\texttt{\scriptsize " + q3log["final_config_sha256"] + "}"])
    a_meta = jload(DATA_DIR / "raw" / "adult_openml_v2_metadata.json")
    c_meta = jload(DATA_DIR / "raw" / "california_housing_metadata.json")
    rows.append([tt("data/raw/adult_openml_v2.csv"), r"\texttt{\scriptsize " + a_meta["csv_sha256"] + "}"])
    rows.append([tt("data/raw/california_housing.csv"), r"\texttt{\scriptsize " + c_meta["csv_sha256"] + "}"])
    write_table("q3_hashes", ["File", "SHA-256"], rows, "ll",
                "Files hashed in the Q3 frozen configuration (verified by \\texttt{src.q3\\_final\\_test}), the Q3 "
                "configuration hash recorded in the Q3 test log, and raw data hashes. "
                + source("q3_final_config.json", "q3_test_evaluation_log.json", "adult_openml_v2_metadata.json",
                         "california_housing_metadata.json"), "tab:q3-hashes", size=r"\footnotesize")

    # test results
    t = read("q5_test_metrics")
    rows = [[esc(r.label) + (" (selected)" if r.selected else ""), num(r.test_accuracy), num(r.test_macro_f1),
             num(r.test_balanced_accuracy), num(r.test_roc_auc), num(r.test_pr_auc), integer(r.test_tn),
             integer(r.test_fp), integer(r.test_fn), integer(r.test_tp), num(r.weighted_score_at_freeze)]
            for _, r in t.iterrows()]
    write_table("q5_test_metrics", ["Model", "Accuracy", "Macro-F1", "Bal. acc.", "ROC-AUC", "PR-AUC", "TN", "FP", "FN",
                                    "TP", "Score"], rows, "lrrrrrrrrrr",
                "Q5e single test-set evaluation of all frozen candidates (threshold \\Threshold; Score = weighted "
                "score at freeze). " + source("q5_test_metrics"), "tab:q5-test", size=r"\scriptsize")

    pc = read("q5_test_per_class")
    rows, prev = [], None
    for _, r in pc.iterrows():
        if prev is not None and r.model != prev:
            rows.append("MIDRULE")
        rows.append([esc(ADULT_LABELS[r.model]) if r.model != prev else "", esc(r["class"]), num(r.precision),
                     num(r.recall), num(r.f1), integer(r.support), integer(r.n_errors)])
        prev = r.model
    write_table("q5_test_per_class", ["Model", "Class", "Precision", "Recall", "F1", "Support", "Errors"], rows,
                "llrrrrr", "Q5e per-class test metrics. " + source("q5_test_per_class"), "tab:q5-test-per-class",
                size=r"\scriptsize")

    cm = read("q5_test_confusion")
    sel = cfg["selected_model"]
    c = cm[cm.model == sel]
    classes = list(dict.fromkeys(c.true_class))
    rows = [[f"True {esc(tc)}"] + [integer(c[(c.true_class == tc) & (c.predicted_class == pcl)]["count"].iloc[0])
                                   for pcl in classes] for tc in classes]
    write_table("q5_test_confusion", ["", *[f"Predicted {esc(pcl)}" for pcl in classes]], rows, "lrr",
                f"Test confusion matrix of the selected model ({esc(cfg['selected_label'])}). "
                + source("q5_test_confusion"), "tab:q5-test-confusion")

    bc = read("q5_test_bootstrap_ci_selected")
    rows = [[esc(r.metric), num(r.point_estimate), num(r.bootstrap_se), f"[{num(r.ci95_low)}, {num(r.ci95_high)}]"]
            for _, r in bc.iterrows()]
    write_table("q5_test_bootstrap", ["Metric", "Point estimate", "Bootstrap SE", "95\\% CI"], rows, "lrrr",
                f"Bootstrap uncertainty of the selected model's test metrics (sampling unit: "
                f"{esc(bc.sampling_unit.iloc[0])}; B = {integer(bc.B.iloc[0])}; seed {int(bc.seed.iloc[0])}; "
                f"{esc(bc.ci_method.iloc[0])}). " + source("q5_test_bootstrap_ci_selected"), "tab:q5-test-bootstrap",
                size=r"\footnotesize")

    from src.q5_robustness import CLIP_COLS, MCAR_RATES, NOISE_SCALES, SEEDS
    macro("MCARRates", ", ".join(f"{v:g}" for v in MCAR_RATES))
    macro("NoiseScales", ", ".join(f"{v:g}" for v in NOISE_SCALES))
    macro("RobSeeds", ", ".join(str(v) for v in SEEDS))
    macro("NRobSeeds", str(len(SEEDS)))
    macro("ClipCols", esc(", ".join(CLIP_COLS)))


# ------------------------------------------------------------------ section 8: LLM usage summary
def llm_usage() -> None:
    lines = (ROOT / "LLM_USAGE_RECORD.md").read_text(encoding="utf-8").splitlines()
    header_par = []
    for ln in lines[1:]:
        if ln.startswith("|"):
            break
        if ln.strip():
            header_par.append(ln.strip())
    entries = []
    for ln in lines:
        if re.match(r"^\| \d+ \|", ln):
            cells = [c.strip() for c in ln.strip().strip("|").split(" | ")]
            entries.append({"n": int(cells[0]), "date": cells[1], "step": cells[2], "files": cells[4]})

    def part(step: str) -> str:
        m = re.match(r"Q(\d)", step)
        return f"Q{m.group(1)}" if m else step.split()[0]
    groups: dict[str, list] = {}
    for e in entries:
        groups.setdefault(part(e["step"]), []).append(e)
    rows = []
    for p, es in groups.items():
        nums = [e["n"] for e in es]
        steps = list(dict.fromkeys(e["step"] for e in es))
        scripts = []
        for e in es:
            for f in re.findall(r"`(src/[^`]+\.py)`", e["files"]):
                if f not in scripts:
                    scripts.append(f)
        dates = sorted({e["date"] for e in es})
        runs, start = [], nums[0]          # compress entry numbers into consecutive runs, e.g. 1--3, 9
        for a, b in zip(nums, nums[1:] + [None]):
            if b != a + 1:
                runs.append(f"{start}--{a}" if a > start else str(a))
                start = b
        rows.append([esc(p), ", ".join(runs), str(len(nums)),
                     esc(", ".join(dates)), esc("; ".join(steps)),
                     esc(", ".join(s.removeprefix("src/") for s in scripts)) if scripts else "--"])
    write_table("llm_usage_summary", ["Part", "Entries", "$n$", "Date", "Steps", "Scripts written or changed"], rows,
                r"lrrl>{\raggedright\arraybackslash}p{3.2cm}>{\raggedright\arraybackslash}X",
                "Summary of \\texttt{LLM\\_USAGE\\_RECORD.md} grouped by part (generated from the file).",
                "tab:llm", size=r"\footnotesize", x=True)
    (OUT_DIR / "llm_usage_header.tex").write_text(esc(" ".join(header_par)).replace("`", "") + "\n", encoding="utf-8")
    macro("NLLMEntries", str(len(entries)))


# ------------------------------------------------------------------ section 9: reproduction commands
def reproduction() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    run = text.split("## Run", 1)[1]
    block = run.split("```bash", 1)[1].split("```", 1)[0].strip("\n")
    block = block.translate(str.maketrans({"–": "-", "—": "-", "…": "...", "→": "->", "≤": "<=", "≥": ">=", "·": "*",
                                           "×": "x"}))
    assert block.isascii(), "non-ASCII character left in the README run block"
    (OUT_DIR / "reproduction_commands.tex").write_text(
        "{\\scriptsize\n\\begin{verbatim}\n" + block + "\n\\end{verbatim}\n}\n", encoding="utf-8")
    env = (ROOT / "results" / "environment.txt").read_text(encoding="utf-8").strip("\n")
    assert env.isascii()
    (OUT_DIR / "environment.tex").write_text(
        "{\\footnotesize\n\\begin{verbatim}\n" + env + "\n\\end{verbatim}\n}\n", encoding="utf-8")
    setup = text.split("## Setup", 1)[1].split("```bash", 1)[1].split("```", 1)[0].strip("\n")
    assert setup.isascii()
    (OUT_DIR / "setup_commands.tex").write_text(
        "{\\footnotesize\n\\begin{verbatim}\n" + setup + "\n\\end{verbatim}\n}\n", encoding="utf-8")


def settings_macros() -> None:
    """Settings quoted in the method text, read from stored tables and the source configuration."""
    tc = read("q2_threshold_curves")
    thr = sorted(tc.threshold.unique())
    macro("ThrMin", f"{thr[0]:g}")
    macro("ThrMax", f"{thr[-1]:g}")
    macro("ThrStep", f"{round(thr[1] - thr[0], 4):g}")
    from src.q2_common import N_JOBS as J2
    from src.q3_common import N_JOBS as J3
    from src.q3_complexity import DEGREES, DEPTHS, POLY_RIDGE_ALPHA, TRAIN_SIZES
    from src.q4_common import N_JOBS as J4
    from src.q5_common import N_JOBS as J5
    macro("NJobsDev", str(max(J2, J3, J4)))
    macro("NJobsQFive", str(J5))
    macro("PolyDegrees", f"{min(DEGREES)}--{max(DEGREES)}")
    macro("PolyRidgeAlpha", f"{POLY_RIDGE_ALPHA:g}")
    macro("TreeDepths", f"{min(DEPTHS)}--{max(DEPTHS)}")
    macro("NLearningSizes", str(len(TRAIN_SIZES)))
    lc = read("q3_learning_curves")
    macro("LearningCurveModels", esc(", ".join(Q3_LABELS.get(m, m) for m in dict.fromkeys(lc.model))))
    from src.q4_boosting import OSC_RANGE
    macro("OscRange", f"{OSC_RANGE:g}")


def write_macros() -> None:
    lines = ["% generated by src/make_report_tables.py -- do not edit"]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in MACROS.items()]
    (OUT_DIR / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets()
    q1_tables()
    q3_audit_tables()
    grids_and_seeds()
    q2_tables()
    q2_error_tables()
    q3_tables()
    q4_tables()
    q5_tables()
    llm_usage()
    reproduction()
    settings_macros()
    write_macros()
    n = len(list(OUT_DIR.glob("*.tex")))
    print(f"wrote {n} files to {OUT_DIR.relative_to(ROOT)} ({len(MACROS)} macros)")


if __name__ == "__main__":
    main()
