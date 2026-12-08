"""Run every Question 2 step in order (requires the Q1 split: python -m src.run_q1).

Usage:
    python -m src.run_q2
"""
from src import q2_errors, q2_evaluate, q2_imbalance, q2_tune

STEPS = [
    ("Q2a-b tuning", q2_tune.main),
    ("Q2c validation evaluation + stored predictions", q2_evaluate.main),
    ("Q2d class-imbalance interventions", q2_imbalance.main),
    ("Q2e validation error analysis", q2_errors.main),
]

if __name__ == "__main__":
    for name, fn in STEPS:
        print(f"\n=== {name} ===")
        fn()
