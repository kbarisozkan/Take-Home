"""Run every Question 3 development step in order (the test evaluation is separate).

Usage:
    python -m src.run_q3          # data, audit, models, complexity, regularization, residuals
    python -m src.q3_final_test   # afterwards, once: frozen models on the locked test partition
"""
from src import q3_audit, q3_complexity, q3_data, q3_models, q3_regularization, q3_residuals

STEPS = [
    ("Q3 data + split + folds", q3_data.main),
    ("Q3a audit", q3_audit.main),
    ("Q3b/d/e models, tuning, metrics, freeze", q3_models.main),
    ("Q3c complexity and learning curves", q3_complexity.main),
    ("Q3d regularization", q3_regularization.main),
    ("Q3e residuals", q3_residuals.main),
]

if __name__ == "__main__":
    for name, fn in STEPS:
        print(f"\n=== {name} ===")
        fn()
