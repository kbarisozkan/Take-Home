"""Q5d multi-criteria selection table + sensitivity analysis; Q5e freezing of the selection rule.

Usage (after q5_cv, q5_robustness, q5_timing):
    python -m src.q5_selection

Criteria (Dummy is a reference only and is not ranked)
    cv_macro_f1           CV macro-F1 mean, fixed 5 folds (Q5a)                      higher is better
    mcar_mean_macro_f1    validation macro-F1 averaged over MCAR rates 0-0.5 (Q5b)  higher is better
    interpretability      fixed score 1-5                                            higher is better
    train_time            log10(training time, s), single core (q5_timing)          lower is better
    inference_time        log10(validation inference time, s), single core          lower is better
    implementation        implementation simplicity score 1-5 (5 = simple)          higher is better
Each criterion is min-max normalised over the 7 candidates to [0, 1] (1 = best); the weighted score
is the weighted sum of the normalised values. Selection rule: highest weighted score with the base
weights; a tie is broken by the higher CV macro-F1.

Sensitivity
    one-at-a-time  each weight multiplied by 0.5 and by 1.5, then all weights renormalised to sum 1
    dirichlet      10,000 weight vectors from Dirichlet(1,...,1), numpy default_rng(42)
    performance    weight 1 on cv_macro_f1, 0 elsewhere

Freezing (Q5e): writes results/models/q5_final_selection.json with the rule, weights, selected model,
SHA-256 of every frozen model file and of the data/split/prediction/input files, and a UTC time stamp.
Once the test set has been evaluated (q5_test_evaluation_log.json exists) this script refuses to run.

Outputs
    results/tables/q5_mcda_raw.csv, q5_mcda_normalized.csv, q5_mcda_sensitivity.csv,
    q5_mcda_dirichlet_winrates.csv, q5_mcda_weights.csv
    results/figures/q5_mcda.png
    results/models/q5_final_selection.json
"""
import json
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, RAW_CSV, ROOT, SEED, SPLITS_JSON, TABLES_DIR
from src.cv import CV_FOLDS_JSON
from src.data import sha256_of
from src.plotting import COLORS, style_axes
from src.q5_common import (
    FREEZE_JSON, MODEL_COLORS, MODEL_LABELS, PRED_DIR, SELECTABLE, SOURCE, TEST_LOG, THRESHOLD, model_file,
)

ORDER = ["logreg", "tree", "naive_bayes", "knn", "forest", "gboost", "adaboost"]   # order of the given scores
INTERPRETABILITY = dict(zip(ORDER, [5, 5, 4, 3, 2, 2, 2]))
IMPLEMENTATION = dict(zip(ORDER, [5, 5, 4, 4, 4, 3, 3]))
CRITERIA = ["cv_macro_f1", "mcar_mean_macro_f1", "interpretability", "train_time", "inference_time",
            "implementation"]
WEIGHTS = dict(zip(CRITERIA, [0.35, 0.20, 0.15, 0.10, 0.10, 0.10]))
COST = {"train_time", "inference_time"}            # lower is better (log10 seconds)
CRIT_LABELS = {"cv_macro_f1": "CV macro-F1", "mcar_mean_macro_f1": "MCAR mean\nmacro-F1 (0–0.5)",
               "interpretability": "interpret-\nability", "train_time": "training time\n(log, inverted)",
               "inference_time": "inference time\n(log, inverted)", "implementation": "implementation\nsimplicity"}
N_DIRICHLET = 10_000
RULE = ("highest weighted score with the base weights in the multi-criteria table (criteria min-max "
        "normalised over the 7 candidates, time criteria on log10 scale and inverted); ties broken by the "
        "higher CV macro-F1; decision threshold P(>50K) >= 0.5; Dummy is a reference only")


def raw_table():
    cv = pd.read_csv(TABLES_DIR / "q5_cv_summary.csv").set_index("model")
    mcar = pd.read_csv(TABLES_DIR / "q5_robustness_mcar_mean.csv").set_index("model")
    tim = pd.read_csv(TABLES_DIR / "q5_timing.csv").set_index("model")
    raw = pd.DataFrame({
        "label": [MODEL_LABELS[m] for m in SELECTABLE],
        "cv_macro_f1": cv.loc[SELECTABLE, "cv_macro_f1_mean"].to_numpy(),
        "cv_macro_f1_sd": cv.loc[SELECTABLE, "cv_macro_f1_sd"].to_numpy(),
        "mcar_mean_macro_f1": mcar.loc[SELECTABLE, "mcar_mean_macro_f1_rates_0_to_0.5"].to_numpy(),
        "interpretability": [INTERPRETABILITY[m] for m in SELECTABLE],
        "train_time_s": tim.loc[SELECTABLE, "train_time_s"].to_numpy(),
        "inference_time_s": tim.loc[SELECTABLE, "val_inference_time_s"].to_numpy(),
        "implementation": [IMPLEMENTATION[m] for m in SELECTABLE],
    }, index=pd.Index(SELECTABLE, name="model"))
    raw["train_time"] = np.log10(raw["train_time_s"])
    raw["inference_time"] = np.log10(raw["inference_time_s"])
    return raw


def normalise(raw):
    out = pd.DataFrame(index=raw.index)
    for c in CRITERIA:
        v = raw[c].astype(float)
        span = v.max() - v.min()
        out[c] = (v.max() - v) / span if c in COST else (v - v.min()) / span
    return out


def winner(norm, raw, w):
    s = norm[CRITERIA].to_numpy() @ np.array([w[c] for c in CRITERIA])
    s = pd.Series(s, index=norm.index)
    best = s[np.isclose(s, s.max(), rtol=0, atol=1e-12)].index
    win = raw.loc[best, "cv_macro_f1"].idxmax()          # tie-break: higher CV macro-F1
    rest = s.drop(win)
    return win, s, rest.idxmax(), s[win] - rest.max()


def main():
    if TEST_LOG.exists():
        sys.exit("The test set has already been evaluated (q5_test_evaluation_log.json). The selection is "
                 "frozen; not recomputing or rewriting anything.")
    raw = raw_table()
    norm = normalise(raw)
    win, score, runner, margin = winner(norm, raw, WEIGHTS)
    norm_out = norm.copy()
    norm_out["weighted_score"] = score
    norm_out["rank"] = score.rank(ascending=False, method="min").astype(int)
    norm_out.insert(0, "label", raw["label"])
    norm_out = norm_out.sort_values("rank")
    raw_out = raw.copy()
    raw_out["train_time_log10"] = raw_out.pop("train_time")
    raw_out["inference_time_log10"] = raw_out.pop("inference_time")
    raw_out.to_csv(TABLES_DIR / "q5_mcda_raw.csv")
    norm_out.to_csv(TABLES_DIR / "q5_mcda_normalized.csv")
    pd.DataFrame({"criterion": CRITERIA, "weight": [WEIGHTS[c] for c in CRITERIA],
                  "direction": ["lower is better (log10 s)" if c in COST else "higher is better" for c in CRITERIA]
                  }).to_csv(TABLES_DIR / "q5_mcda_weights.csv", index=False)

    # sensitivity
    sens = [{"scenario": "base", "changed_criterion": "", "factor": 1.0, **{f"w_{c}": WEIGHTS[c] for c in CRITERIA},
             "winner": win, "winner_score": score[win], "runner_up": runner, "margin": margin}]
    for c in CRITERIA:
        for f in (0.5, 1.5):
            w = dict(WEIGHTS)
            w[c] *= f
            tot = sum(w.values())
            w = {k: v / tot for k, v in w.items()}
            wn, s, ru, mg = winner(norm, raw, w)
            sens.append({"scenario": "one-at-a-time", "changed_criterion": c, "factor": f,
                         **{f"w_{k}": w[k] for k in CRITERIA}, "winner": wn, "winner_score": s[wn],
                         "runner_up": ru, "margin": mg})
    w_perf = {c: float(c == "cv_macro_f1") for c in CRITERIA}
    wn, s, ru, mg = winner(norm, raw, w_perf)
    sens.append({"scenario": "performance only", "changed_criterion": "cv_macro_f1 = 1, others 0", "factor": np.nan,
                 **{f"w_{k}": w_perf[k] for k in CRITERIA}, "winner": wn, "winner_score": s[wn],
                 "runner_up": ru, "margin": mg})
    rng = np.random.default_rng(SEED)
    W = rng.dirichlet(np.ones(len(CRITERIA)), size=N_DIRICHLET)
    S = W @ norm[CRITERIA].to_numpy().T
    wins = pd.Series(np.asarray(norm.index)[S.argmax(axis=1)]).value_counts().reindex(SELECTABLE, fill_value=0)
    dirich = pd.DataFrame({"model": SELECTABLE, "label": [MODEL_LABELS[m] for m in SELECTABLE],
                           "wins": wins.to_numpy(), "win_rate": wins.to_numpy() / N_DIRICHLET,
                           "mean_rank": pd.DataFrame(S, columns=norm.index).rank(axis=1, ascending=False)
                           .mean().reindex(SELECTABLE).to_numpy(),
                           "n_weight_sets": N_DIRICHLET, "alpha": 1.0, "seed": SEED})
    dirich = dirich.sort_values("wins", ascending=False)
    dirich.to_csv(TABLES_DIR / "q5_mcda_dirichlet_winrates.csv", index=False)
    sens.append({"scenario": "dirichlet summary", "changed_criterion": f"{N_DIRICHLET} draws of Dirichlet(1)",
                 "factor": np.nan, "winner": dirich.iloc[0]["model"],
                 "winner_score": np.nan, "runner_up": dirich.iloc[1]["model"],
                 "margin": dirich.iloc[0]["win_rate"] - dirich.iloc[1]["win_rate"]})
    sens = pd.DataFrame(sens)
    sens["winner_equals_base"] = sens["winner"] == win
    sens.to_csv(TABLES_DIR / "q5_mcda_sensitivity.csv", index=False)
    plot(raw, norm_out, sens, dirich, win)
    freeze(raw, norm_out, win, score)

    pd.set_option("display.width", 220)
    print(raw_out.drop(columns="label").round(4).to_string())
    print(norm_out.round(3).to_string())
    print(sens[["scenario", "changed_criterion", "factor", "winner", "runner_up", "margin"]].round(4)
          .to_string(index=False))
    print(dirich.round(4).to_string(index=False))
    print(f"SELECTED: {win}")


def freeze(raw, norm_out, win, score):
    q2 = pd.read_csv(TABLES_DIR / "q2_best_params.csv").set_index("model")
    q4 = pd.read_csv(TABLES_DIR / "q4_best_params.csv").set_index("model")
    cands = {}
    for m in ["dummy"] + SELECTABLE:
        t = q2 if SOURCE[m] == "q2" else q4
        f = model_file(m)
        cands[m] = {"label": MODEL_LABELS[m], "file": f.relative_to(ROOT).as_posix(), "sha256": sha256_of(f),
                    "params": json.loads(t.loc[m, "best_params"]), "selectable": m in SELECTABLE}
    files = [RAW_CSV, SPLITS_JSON, CV_FOLDS_JSON,
             PRED_DIR / "q2_oof_train.csv", PRED_DIR / "q2_val_predictions.csv",
             PRED_DIR / "q4_oof_train.csv", PRED_DIR / "q4_val_predictions.csv",
             TABLES_DIR / "q5_cv_summary.csv", TABLES_DIR / "q5_robustness_mcar_mean.csv",
             TABLES_DIR / "q5_timing.csv", TABLES_DIR / "q5_mcda_normalized.csv"]
    cfg = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED, "threshold": THRESHOLD, "selection_rule": RULE,
        "weights": WEIGHTS, "criteria_direction": {c: ("lower" if c in COST else "higher") for c in CRITERIA},
        "interpretability_scores": INTERPRETABILITY, "implementation_scores": IMPLEMENTATION,
        "weighted_scores": {m: float(score[m]) for m in score.sort_values(ascending=False).index},
        "selected_model": win, "selected_label": MODEL_LABELS[win],
        "candidates": cands,
        "file_sha256": {p.relative_to(ROOT).as_posix(): sha256_of(p) for p in files},
        "note": "models are used exactly as frozen (trained on the training partition); the test set is "
                "evaluated once by src.q5_final_test; nothing is changed after the test",
    }
    FREEZE_JSON.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def plot(raw, norm_out, sens, dirich, win):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4), gridspec_kw={"width_ratios": [2.3, 1]})
    ax = axes[0]
    models = norm_out.index.tolist()
    mat = norm_out[CRITERIA + ["weighted_score"]].to_numpy(dtype=float)
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    fmt = {"cv_macro_f1": "{:.4f}", "mcar_mean_macro_f1": "{:.4f}", "interpretability": "{:.0f}",
           "train_time": "{:.2f} s", "inference_time": "{:.3f} s", "implementation": "{:.0f}"}
    rawv = {"train_time": "train_time_s", "inference_time": "inference_time_s"}
    for i, m in enumerate(models):
        for j, c in enumerate(CRITERIA + ["weighted_score"]):
            val = mat[i, j]
            txt = f"{val:.3f}" if c == "weighted_score" else \
                fmt[c].format(raw.loc[m, rawv.get(c, c)]) + f"\n({val:.2f})"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if val > 0.6 else COLORS["text"])
    ax.set_xticks(range(len(CRITERIA) + 1),
                  [f"{CRIT_LABELS[c]}\nw={WEIGHTS[c]:.2f}" for c in CRITERIA] + ["weighted\nscore"], fontsize=8)
    ax.set_yticks(range(len(models)), [f"{MODEL_LABELS[m]}" + ("  ← selected" if m == win else "")
                                       for m in models], fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Raw value (normalised 0–1, 1 = best); rows ordered by weighted score", loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("normalised value", fontsize=8)
    ax = axes[1]
    d = dirich.sort_values("win_rate")
    ax.barh([MODEL_LABELS[m] for m in d["model"]], d["win_rate"], color=[MODEL_COLORS[m] for m in d["model"]])
    for yv, (r, n) in enumerate(zip(d["win_rate"], d["wins"])):
        ax.text(r + 0.01, yv, f"{r:.2%} ({n:,})", va="center", fontsize=8, color=COLORS["text"])
    oat = sens[sens["scenario"] == "one-at-a-time"]
    perf = sens[sens["scenario"] == "performance only"].iloc[0]
    ax.set_xlim(0, max(1.0, d["win_rate"].max() + 0.3))
    ax.set_xlabel("share of weight sets won")
    ax.set_title(f"Wins over {N_DIRICHLET:,} Dirichlet(1) weight vectors\n"
                 f"one-at-a-time ±50%: {int((oat['winner'] == win).sum())}/{len(oat)} won by {MODEL_LABELS[win]}\n"
                 f"performance only: {MODEL_LABELS[perf['winner']]}", loc="left", fontsize=9)
    style_axes(ax, grid_axis="x")
    fig.suptitle("Q5d multi-criteria selection", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES_DIR / "q5_mcda.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
