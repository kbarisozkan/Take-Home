"""Q1c - fit the shared preprocessing variants on the training partition only and record
what they produce (structure check; no model is trained here).

Usage:
    python -m src.q1_pipeline

Outputs
    results/tables/q1_preprocessing_summary.csv   one row per preprocessing variant
    results/tables/q1_preprocessing_steps.csv     column group -> steps -> fitted parameters source
    results/tables/q1_model_family_variants.csv   which variant each model family uses
    results/tables/q1_preprocessing_features.csv  output feature names (scaled variant)
"""
import numpy as np
import pandas as pd

from src.config import DROP_FEATURES, TABLES_DIR
from src.data import feature_columns, get_partition
from src.preprocessing import CAT_MISSING_TOKEN, MODEL_FAMILY_VARIANT, build_preprocessor


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    X_tr, _ = get_partition("train")
    X_val, _ = get_partition("val")
    num, cat = feature_columns()

    rows = []
    for name, scale in (("scaled (linear / distance-based)", True), ("unscaled (tree-based)", False)):
        prep = build_preprocessor(scale=scale).fit(X_tr)  # training rows only
        Z_tr = prep.transform(X_tr)
        Z_val = prep.transform(X_val)
        n_num = len(num)
        ohe = prep.named_transformers_["cat"].named_steps["onehot"]
        # validation rows whose category was unseen in training -> all-zero block for that column
        unseen_rows = 0
        offset = n_num
        for cats in ohe.categories_:
            block = Z_val[:, offset:offset + len(cats)]
            unseen_rows += int((block.sum(axis=1) == 0).sum())
            offset += len(cats)
        rows.append({
            "variant": name,
            "fitted_on": f"train partition ({len(X_tr)} rows)",
            "n_input_columns": len(num) + len(cat),
            "n_numeric_inputs": len(num),
            "n_categorical_inputs": len(cat),
            "n_output_features": Z_tr.shape[1],
            "n_onehot_features": Z_tr.shape[1] - n_num,
            "train_numeric_max_abs_mean": float(np.abs(Z_tr[:, :n_num].mean(axis=0)).max()),
            "train_numeric_mean_std": float(Z_tr[:, :n_num].std(axis=0).mean()),
            "val_numeric_max_abs_mean": float(np.abs(Z_val[:, :n_num].mean(axis=0)).max()),
            "val_cells_with_unseen_category": unseen_rows,
            "any_nan_after_transform": bool(np.isnan(Z_tr).any() or np.isnan(Z_val).any()),
        })
        if scale:
            pd.DataFrame({"feature": prep.get_feature_names_out()}).to_csv(
                TABLES_DIR / "q1_preprocessing_features.csv", index=False)
    pd.DataFrame(rows).to_csv(TABLES_DIR / "q1_preprocessing_summary.csv", index=False)

    steps = pd.DataFrame([
        {"column_group": "numeric", "columns": ";".join(num), "variant": "scaled",
         "steps": "SimpleImputer(median) -> StandardScaler", "parameters_learned_from": "training rows of the current fit"},
        {"column_group": "numeric", "columns": ";".join(num), "variant": "unscaled",
         "steps": "SimpleImputer(median)", "parameters_learned_from": "training rows of the current fit"},
        {"column_group": "categorical", "columns": ";".join(cat), "variant": "scaled and unscaled",
         "steps": f"SimpleImputer(constant='{CAT_MISSING_TOKEN}') -> OneHotEncoder(handle_unknown='ignore')",
         "parameters_learned_from": "training rows of the current fit"},
        {"column_group": "dropped", "columns": ";".join(DROP_FEATURES), "variant": "all",
         "steps": "not used as model input", "parameters_learned_from": "-"},
    ])
    steps.to_csv(TABLES_DIR / "q1_preprocessing_steps.csv", index=False)
    pd.DataFrame([{"model_family": k, "preprocessing_variant": v}
                  for k, v in MODEL_FAMILY_VARIANT.items()]).to_csv(
        TABLES_DIR / "q1_model_family_variants.csv", index=False)
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
