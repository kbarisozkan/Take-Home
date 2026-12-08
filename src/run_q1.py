"""Run every Question 1 step in order.

Usage:
    python -m src.run_q1
"""
from src import env_info, q1_audit, q1_leakage, q1_pipeline, q1_protocol_diagram, q1_split
from src.data import download_raw

STEPS = [
    ("environment summary", env_info.main),
    ("download / verify raw data", download_raw),
    ("Q1b split", q1_split.main),
    ("Q1a audit", q1_audit.main),
    ("Q1c preprocessing check", q1_pipeline.main),
    ("Q1d leakage demonstration", q1_leakage.main),
    ("Q1e protocol diagram", q1_protocol_diagram.main),
]

if __name__ == "__main__":
    for name, fn in STEPS:
        print(f"\n=== {name} ===")
        fn()
