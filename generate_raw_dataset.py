"""
Synthetic dataset generator for data-mining-starter-2025
Schema: age,gender,income,target
Usage:
  python generate_raw_dataset.py 4000 data/raw.csv
"""
import sys
import numpy as np
import pandas as pd

def make_dataset(n=3000, seed=2025):
    rng = np.random.default_rng(seed)
    ages = np.clip(rng.normal(loc=33, scale=10, size=n).round().astype(int), 18, 65)
    genders = rng.choice(['M','F'], size=n, p=[0.5, 0.5])
    incomes = rng.gamma(shape=4.0, scale=1200.0, size=n) + 1200
    incomes = np.clip(incomes, 1500, 12000)
    incomes = (np.round(incomes / 100) * 100).astype(int)
    logit = (
        -0.8
        + 0.00045 * (incomes - 5000)
        - 0.018 * (ages - 35)
        + 0.20 * (genders == 'F')
    )
    probs = 1 / (1 + np.exp(-logit))
    targets = (rng.random(n) < probs).astype(int)
    return pd.DataFrame({
        "age": ages,
        "gender": genders,
        "income": incomes,
        "target": targets,
    })

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    out = sys.argv[2] if len(sys.argv) > 2 else "data/raw.csv"
    df = make_dataset(n=n)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out}")
