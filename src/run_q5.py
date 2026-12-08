"""Run every Question 5 step up to the frozen selection (requires run_q1, run_q2 and run_q4).

Usage:
    python -m src.run_q5
    python -m src.q5_final_test        # afterwards, ONCE: single evaluation on the locked test set

The test set is not used here. q5_timing measures run times: run it without other heavy jobs.
"""
from src import q5_bootstrap, q5_cv, q5_robustness, q5_selection, q5_timing

STEPS = [
    ("Q5a fold-level CV scores", q5_cv.main),
    ("Q5b robustness (MCAR, Gaussian noise)", q5_robustness.main),
    ("Q5c paired bootstrap of macro-F1 differences", q5_bootstrap.main),
    ("Q5d input: training / inference time", q5_timing.main),
    ("Q5d multi-criteria selection + Q5e freezing", q5_selection.main),
]

if __name__ == "__main__":
    for name, fn in STEPS:
        print(f"\n=== {name} ===")
        fn()
