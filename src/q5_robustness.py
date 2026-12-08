"""Q5b - controlled robustness study on the validation partition (frozen models, threshold 0.5).

Usage:
    python -m src.q5_robustness

Scenarios (every perturbed copy of the validation features is generated once and scored by every
model, so all models see the same rows and the same perturbations)
    mcar   missing completely at random: each feature cell (all 12 raw features) is set to NaN
           independently with probability r, r in {0, 0.1, 0.2, 0.3, 0.5}; the frozen pipelines
           impute it (numeric median / categorical 'Missing', both learned on the training partition)
    noise  Gaussian noise on the 5 numeric features: x + N(0, (k * SD_train)^2), k in
           {0, 0.1, 0.25, 0.5, 1.0}; age, education-num and hours-per-week clipped to their
           training min-max range; capital-gain and capital-loss not clipped
Each severity is repeated with 5 seeds (42..46); random generator per (scenario, severity, seed).

Outputs
    results/tables/q5_robustness_runs.csv       model x scenario x severity x seed
    results/tables/q5_robustness_summary.csv    mean and SD over seeds
    results/tables/q5_robustness_mcar_mean.csv  per model mean macro-F1 over the MCAR rates 0-0.5 (Q5d)
    results/tables/q5_robustness_perturbation_check.csv
    results/figures/q5_robustness.png
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.config import FIGURES_DIR, SEED, TABLES_DIR
from src.data import feature_columns, get_partition
from src.plotting import COLORS, style_axes
from src.q5_common import CANDIDATES, MODEL_COLORS, MODEL_LABELS, MODEL_MARKERS, THRESHOLD, load_candidate

MCAR_RATES = [0.0, 0.1, 0.2, 0.3, 0.5]
NOISE_SCALES = [0.0, 0.1, 0.25, 0.5, 1.0]
SEEDS = [SEED + i for i in range(5)]
CLIP_COLS = ["age", "education-num", "hours-per-week"]
SCENARIOS = {"mcar": MCAR_RATES, "noise": NOISE_SCALES}
SCENARIO_ID = {"mcar": 1, "noise": 2}


def perturb(X, scenario, sev_idx, severity, seed, stats):
    rng = np.random.default_rng([seed, SCENARIO_ID[scenario], sev_idx])
    Xp = X.copy()
    if scenario == "mcar":
        mask = rng.random(X.shape) < severity
        Xp = Xp.mask(mask)
        return Xp, {"cells_set_missing": int(mask.sum()), "fraction_cells_missing": float(mask.mean())}
    num = stats.index.tolist()
    noise = rng.normal(0.0, 1.0, size=(len(X), len(num))) * (severity * stats["sd"].to_numpy())
    Xp[num] = X[num].astype(float).to_numpy() + noise
    for c in CLIP_COLS:
        Xp[c] = Xp[c].clip(stats.loc[c, "min"], stats.loc[c, "max"])
    return Xp, {"mean_abs_change_age": float((Xp["age"] - X["age"]).abs().mean()),
                "mean_abs_change_capital-gain": float((Xp["capital-gain"] - X["capital-gain"]).abs().mean())}


def main():
    X_tr, _ = get_partition("train")
    X, y = get_partition("val")
    num, _ = feature_columns()
    stats = pd.DataFrame({"sd": X_tr[num].std(ddof=1), "min": X_tr[num].min(), "max": X_tr[num].max()})
    models = {m: load_candidate(m) for m in CANDIDATES}
    runs, checks = [], []
    t0 = time.perf_counter()
    for scenario, levels in SCENARIOS.items():
        for i, sev in enumerate(levels):
            for seed in SEEDS:
                Xp, info = perturb(X, scenario, i, sev, seed, stats)
                checks.append({"scenario": scenario, "severity": sev, "seed": seed, **info})
                for m, est in models.items():
                    pred = (est.predict_proba(Xp)[:, 1] >= THRESHOLD).astype(int)
                    runs.append({"scenario": scenario, "severity": sev, "seed": seed, "model": m,
                                 "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
                                 "accuracy": accuracy_score(y, pred)})
            print(f"{scenario} {sev:g} done ({time.perf_counter() - t0:.0f}s)", flush=True)
    runs = pd.DataFrame(runs)
    runs.to_csv(TABLES_DIR / "q5_robustness_runs.csv", index=False)
    pd.DataFrame(checks).to_csv(TABLES_DIR / "q5_robustness_perturbation_check.csv", index=False)
    summ = (runs.groupby(["scenario", "severity", "model"])
            .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                 accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"), n_seeds=("seed", "nunique"))
            .reset_index())
    clean = summ[summ["severity"] == 0].set_index(["scenario", "model"])["macro_f1_mean"]
    summ["macro_f1_drop_vs_clean"] = [clean[(s, m)] - v for s, m, v in
                                      zip(summ["scenario"], summ["model"], summ["macro_f1_mean"])]
    summ.insert(1, "severity_meaning", summ["scenario"].map({"mcar": "fraction of cells set to NaN",
                                                             "noise": "noise SD in units of training SD"}))
    summ.to_csv(TABLES_DIR / "q5_robustness_summary.csv", index=False)
    mcar = (summ[summ["scenario"] == "mcar"].groupby("model")["macro_f1_mean"].mean()
            .rename("mcar_mean_macro_f1_rates_0_to_0.5").reindex(CANDIDATES).reset_index())
    mcar["rates_averaged"] = ";".join(f"{r:g}" for r in MCAR_RATES)
    mcar.to_csv(TABLES_DIR / "q5_robustness_mcar_mean.csv", index=False)
    plot(summ)
    pd.set_option("display.width", 200)
    print(summ.pivot_table(index="model", columns=["scenario", "severity"], values="macro_f1_mean")
          .reindex(CANDIDATES).round(4).to_string())
    print(mcar.round(4).to_string(index=False))


def plot(summ):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
    titles = {"mcar": "MCAR: fraction of feature cells set to missing",
              "noise": "Gaussian noise on numeric features (SD × training SD)"}
    for ax, sc in zip(axes, SCENARIOS):
        d = summ[summ["scenario"] == sc]
        for m in CANDIDATES:
            dm = d[d["model"] == m].sort_values("severity")
            ax.errorbar(dm["severity"], dm["macro_f1_mean"], yerr=dm["macro_f1_sd"], color=MODEL_COLORS[m],
                        marker=MODEL_MARKERS[m], markersize=6 if m != "dummy" else 9, linewidth=1.8, capsize=3,
                        linestyle="--" if m == "dummy" else "-", label=MODEL_LABELS[m])
        ax.set_xticks(SCENARIOS[sc])
        ax.set_xlabel("severity")
        ax.set_title(titles[sc], loc="left", fontsize=10)
        style_axes(ax, grid_axis="both")
    axes[0].set_ylabel("validation macro-F1 (threshold 0.5), mean ± SD over 5 seeds")
    axes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle("Q5b robustness on the validation partition – same rows and perturbations for every model",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES_DIR / "q5_robustness.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
