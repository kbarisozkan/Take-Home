"""Run every Question 4 step in order (requires Q1 split and Q2 models: run_q1, run_q2).

Usage:
    python -m src.run_q4
"""
from src import q4_boosting, q4_compare, q4_forest, q4_tree, q4_tune

STEPS = [
    ("Q4a-d tuning (DT, RF, AdaBoost, GB)", q4_tune.main),
    ("Q4b decision tree criterion + depth-3 tree", q4_tree.main),
    ("Q4c random forest sweeps + tree correlation", q4_forest.main),
    ("Q4d boosting staged curves", q4_boosting.main),
    ("Q4e comparison, importance, stored predictions", q4_compare.main),
]

if __name__ == "__main__":
    for name, fn in STEPS:
        print(f"\n=== {name} ===")
        fn()
