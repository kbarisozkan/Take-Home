"""Q1a - dataset audit.

Usage (after src.q1_split):
    python -m src.q1_audit

Scopes
    full   descriptive counts on all 48,842 rows (no model is fitted; target used only for
           the overall class distribution)
    train  statistics that inform preprocessing decisions, computed on the training
           partition only; target-conditional statistics are reported only for this scope

Outputs
    results/tables/q1_audit.csv            long format: scope, section, variable, metric, value
    results/tables/q1_audit_variables.csv  one row per raw variable
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import (
    CATEGORICAL_COLS, DROP_FEATURES, NUMERIC_COLS, POSITIVE_LABEL, TABLES_DIR, TARGET_COL,
)
from src.data import feature_columns, load_raw, load_splits

RARE_PCT = 1.0      # level share below this (%) -> "rare"
VERY_RARE_N = 10    # level count below this -> "very rare"
FEATURES = NUMERIC_COLS + CATEGORICAL_COLS


class Audit:
    def __init__(self):
        self.rows = []

    def add(self, scope, section, variable, metric, value):
        if isinstance(value, (np.floating, float)):
            value = round(float(value), 6)
        elif isinstance(value, np.integer):
            value = int(value)
        self.rows.append({"scope": scope, "section": section, "variable": variable,
                          "metric": metric, "value": value})


def iqr_bounds(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def audit_scope(a, df, scope, df_val=None):
    n = len(df)
    y = (df[TARGET_COL] == POSITIVE_LABEL).astype(int)
    num_model, cat_model = feature_columns()
    model_feats = num_model + cat_model

    # dataset
    a.add(scope, "dataset", "-", "n_rows", n)
    a.add(scope, "dataset", "-", "n_raw_features", len(FEATURES))
    a.add(scope, "dataset", "-", "n_model_features", len(model_feats))
    a.add(scope, "dataset", "-", "excluded_from_model", ";".join(DROP_FEATURES))

    # types / missing
    for c in FEATURES:
        a.add(scope, "type", c, "kind", "numeric" if c in NUMERIC_COLS else "categorical")
        a.add(scope, "type", c, "n_unique", df[c].nunique(dropna=True))
        a.add(scope, "type", c, "used_in_model", c in model_feats)
        a.add(scope, "missing", c, "n_missing", int(df[c].isna().sum()))
        a.add(scope, "missing", c, "pct_missing", df[c].isna().mean() * 100)
    a.add(scope, "missing", "-", "rows_with_any_missing", int(df[FEATURES].isna().any(axis=1).sum()))
    a.add(scope, "missing", "-", "pct_rows_with_any_missing", df[FEATURES].isna().any(axis=1).mean() * 100)
    wc_na, oc_na = df["workclass"].isna(), df["occupation"].isna()
    a.add(scope, "missing", "workclass&occupation", "both_missing", int((wc_na & oc_na).sum()))
    a.add(scope, "missing", "occupation", "missing_with_workclass_present", int((oc_na & ~wc_na).sum()))
    a.add(scope, "missing", "occupation", "workclass_of_those_rows",
          ";".join(f"{k}={v}" for k, v in df.loc[oc_na & ~wc_na, "workclass"].value_counts().items()))

    # duplicates
    a.add(scope, "duplicates", "all columns", "n_duplicate_rows", int(df[FEATURES + [TARGET_COL]].duplicated().sum()))
    a.add(scope, "duplicates", "raw features", "n_duplicate_rows", int(df[FEATURES].duplicated().sum()))
    a.add(scope, "duplicates", "model features", "n_duplicate_rows", int(df[model_feats].duplicated().sum()))
    a.add(scope, "duplicates", "model features+target", "n_duplicate_rows",
          int(df[model_feats + [TARGET_COL]].duplicated().sum()))

    # class distribution
    vc = df[TARGET_COL].value_counts()
    for lab, cnt in vc.items():
        a.add(scope, "class_distribution", TARGET_COL, f"count[{lab}]", int(cnt))
        a.add(scope, "class_distribution", TARGET_COL, f"pct[{lab}]", cnt / n * 100)
    a.add(scope, "class_distribution", TARGET_COL, "imbalance_ratio_major_to_minor", vc.max() / vc.min())

    # numeric distributions and outliers
    for c in NUMERIC_COLS:
        s = df[c]
        lo, hi = iqr_bounds(s)
        out = (s < lo) | (s > hi)
        for m, v in (("min", s.min()), ("q1", s.quantile(0.25)), ("median", s.median()),
                     ("q3", s.quantile(0.75)), ("max", s.max()), ("mean", s.mean()),
                     ("std", s.std()), ("skewness", s.skew()), ("pct_zero", (s == 0).mean() * 100),
                     ("iqr_lower", lo), ("iqr_upper", hi), ("n_iqr_outliers", int(out.sum())),
                     ("pct_iqr_outliers", out.mean() * 100)):
            a.add(scope, "numeric_outliers", c, m, v)
    nz_gain = df.loc[df["capital-gain"] > 0, "capital-gain"]
    nz_loss = df.loc[df["capital-loss"] > 0, "capital-loss"]
    for c, s in (("capital-gain", nz_gain), ("capital-loss", nz_loss)):
        lo, hi = iqr_bounds(s)
        a.add(scope, "numeric_outliers", c, "n_iqr_outliers_among_nonzero", int(((s < lo) | (s > hi)).sum()))

    # special / anomalous codes
    specials = [("capital-gain", 99999), ("age", 90), ("hours-per-week", 99)]
    for c, v in specials:
        mask = df[c] == v
        a.add(scope, "special_values", c, f"n_eq_{v}", int(mask.sum()))
        a.add(scope, "special_values", c, f"pct_eq_{v}", mask.mean() * 100)
        a.add(scope, "special_values", c, "next_largest_value", df.loc[df[c] < v, c].max())
        if scope == "train":
            a.add(scope, "special_values", c, f"pos_rate_given_eq_{v}",
                  y[mask].mean() if mask.any() else np.nan)
    a.add(scope, "special_values", "capital-gain&capital-loss", "n_both_nonzero",
          int(((df["capital-gain"] > 0) & (df["capital-loss"] > 0)).sum()))

    # categorical levels / rare categories
    for c in CATEGORICAL_COLS:
        vcc = df[c].value_counts(dropna=True)
        pct = vcc / n * 100
        rare = pct[pct < RARE_PCT]
        very_rare = vcc[vcc < VERY_RARE_N]
        a.add(scope, "rare_categories", c, "n_levels", len(vcc))
        a.add(scope, "rare_categories", c, "top_level", f"{vcc.index[0]} ({pct.iloc[0]:.2f}%)")
        a.add(scope, "rare_categories", c, f"n_levels_lt_{RARE_PCT:g}pct", len(rare))
        a.add(scope, "rare_categories", c, f"rows_in_levels_lt_{RARE_PCT:g}pct", int(vcc[rare.index].sum()))
        a.add(scope, "rare_categories", c, f"levels_lt_{VERY_RARE_N}_rows",
              ";".join(f"{k}={v}" for k, v in very_rare.items()) or "none")

    # problematic predictors
    edu = df.groupby("education")["education-num"].nunique()
    edu_rev = df.groupby("education-num")["education"].nunique()
    a.add(scope, "problematic", "education/education-num", "max_edu_num_per_education", int(edu.max()))
    a.add(scope, "problematic", "education/education-num", "max_education_per_edu_num", int(edu_rev.max()))
    a.add(scope, "problematic", "education/education-num", "one_to_one_mapping",
          bool(edu.max() == 1 and edu_rev.max() == 1))
    a.add(scope, "problematic", "fnlwgt", "description", "census sampling weight (CPS), not a personal attribute")
    a.add(scope, "problematic", "fnlwgt", "min", df["fnlwgt"].min())
    a.add(scope, "problematic", "fnlwgt", "max", df["fnlwgt"].max())
    a.add(scope, "problematic", "capital-gain", "code_99999_is_top_code",
          "value 99999 far above next largest value; possible top-code or sentinel")
    rel_sex = pd.crosstab(df["relationship"], df["sex"])
    a.add(scope, "problematic", "relationship/sex", "Husband&Female", int(rel_sex.loc["Husband", "Female"]))
    a.add(scope, "problematic", "relationship/sex", "Wife&Male", int(rel_sex.loc["Wife", "Male"]))
    a.add(scope, "problematic", "native-country", "pct_United-States",
          (df["native-country"] == "United-States").mean() * 100)

    if scope == "train":
        for c in num_model + ["fnlwgt"]:
            rho, p = spearmanr(df[c], y)
            a.add(scope, "target_association", c, "spearman_rho_with_target", rho)
            a.add(scope, "target_association", c, "spearman_p", p)
        for c in ("workclass", "occupation", "native-country"):
            a.add(scope, "target_association", c, "pos_rate_when_missing", y[df[c].isna()].mean())
            a.add(scope, "target_association", c, "pos_rate_when_present", y[df[c].notna()].mean())
        if df_val is not None:
            for c in CATEGORICAL_COLS:
                unseen = set(df_val[c].dropna()) - set(df[c].dropna())
                a.add("val_vs_train", "unseen_categories", c, "n_val_levels_unseen_in_train", len(unseen))
                a.add("val_vs_train", "unseen_categories", c, "n_val_rows_with_unseen_level",
                      int(df_val[c].isin(unseen).sum()))


def variable_table(df, df_tr):
    num_model, cat_model = feature_columns()
    rows = []
    for c in FEATURES:
        r = {"variable": c, "kind": "numeric" if c in NUMERIC_COLS else "categorical",
             "used_in_model": c in num_model + cat_model,
             "n_unique_full": df[c].nunique(), "n_missing_full": int(df[c].isna().sum()),
             "pct_missing_full": round(df[c].isna().mean() * 100, 3),
             "n_missing_train": int(df_tr[c].isna().sum()),
             "pct_missing_train": round(df_tr[c].isna().mean() * 100, 3)}
        if c in NUMERIC_COLS:
            s = df_tr[c]
            lo, hi = iqr_bounds(s)
            r.update({"train_min": s.min(), "train_median": s.median(), "train_max": s.max(),
                      "train_skew": round(s.skew(), 3), "train_pct_zero": round((s == 0).mean() * 100, 3),
                      "train_n_iqr_outliers": int(((s < lo) | (s > hi)).sum())})
        else:
            vc = df_tr[c].value_counts()
            pct = vc / len(df_tr) * 100
            r.update({"train_n_levels": len(vc), "train_top_level": vc.index[0],
                      "train_top_level_pct": round(pct.iloc[0], 3),
                      f"train_n_levels_lt_{RARE_PCT:g}pct": int((pct < RARE_PCT).sum()),
                      f"train_n_levels_lt_{VERY_RARE_N}_rows": int((vc < VERY_RARE_N).sum())})
        flags = []
        if df[c].isna().any():
            flags.append("missing values (NaN; '?' in original UCI files)")
        if c == "fnlwgt":
            flags.append("sampling weight; excluded from model features")
        if c == "education":
            flags.append("one-to-one with education-num; excluded from model features")
        if c == "capital-gain":
            flags.append("99999 top-code; heavy zero inflation")
        if c == "capital-loss":
            flags.append("heavy zero inflation")
        if c == "native-country":
            flags.append("dominant level + many rare levels")
        if c == "relationship":
            flags.append("Husband/Wife levels encode sex")
        if c == "age":
            flags.append("max value 90 (possible top-code)")
        if c == "hours-per-week":
            flags.append("max value 99 (possible top-code)")
        r["flags"] = "; ".join(flags)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    sp = load_splits()
    df_tr = df.iloc[sp["train"]].reset_index(drop=True)
    df_val = df.iloc[sp["val"]].reset_index(drop=True)
    a = Audit()
    audit_scope(a, df, "full")
    audit_scope(a, df_tr, "train", df_val=df_val)
    long = pd.DataFrame(a.rows)
    long.to_csv(TABLES_DIR / "q1_audit.csv", index=False)
    var = variable_table(df, df_tr)
    var.to_csv(TABLES_DIR / "q1_audit_variables.csv", index=False)
    pd.set_option("display.width", 200, "display.max_colwidth", 80)
    print(long.to_string(index=False))


if __name__ == "__main__":
    main()
