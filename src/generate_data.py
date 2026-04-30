"""
generate_data.py
Generates a synthetic credit-card transaction dataset (~10 000 rows, ~2 % fraud).
Saves to  data/transactions.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng  = np.random.default_rng(SEED)

N_NORMAL = 9_800
N_FRAUD  = 200
N        = N_NORMAL + N_FRAUD

def make_normal():
    return {
        "amount":       rng.lognormal(mean=3.5, sigma=1.2, size=N_NORMAL),
        "hour":         rng.integers(6, 23,  size=N_NORMAL),
        "day_of_week":  rng.integers(0,  7,  size=N_NORMAL),
        "v1":           rng.normal(0, 1,     size=N_NORMAL),
        "v2":           rng.normal(0, 1,     size=N_NORMAL),
        "v3":           rng.normal(0, 1,     size=N_NORMAL),
        "v4":           rng.normal(0, 1,     size=N_NORMAL),
        "v5":           rng.normal(0, 1,     size=N_NORMAL),
        "distance_from_home":  rng.exponential(scale=10,  size=N_NORMAL),
        "distance_from_last":  rng.exponential(scale=5,   size=N_NORMAL),
        "ratio_to_median":     rng.uniform(0.5, 2.0,      size=N_NORMAL),
        "is_foreign":          rng.choice([0, 1], size=N_NORMAL, p=[0.95, 0.05]),
        "is_online":           rng.choice([0, 1], size=N_NORMAL, p=[0.60, 0.40]),
        "Class": np.zeros(N_NORMAL, dtype=int),
    }

def make_fraud():
    return {
        "amount":       rng.lognormal(mean=4.5, sigma=1.5, size=N_FRAUD),
        "hour":         rng.choice([0,1,2,3,22,23], size=N_FRAUD),   # odd hours
        "day_of_week":  rng.integers(0, 7, size=N_FRAUD),
        "v1":           rng.normal(-3, 1.5, size=N_FRAUD),
        "v2":           rng.normal( 3, 1.5, size=N_FRAUD),
        "v3":           rng.normal(-2, 1.5, size=N_FRAUD),
        "v4":           rng.normal( 2, 1.5, size=N_FRAUD),
        "v5":           rng.normal(-1, 2,   size=N_FRAUD),
        "distance_from_home":  rng.exponential(scale=80,  size=N_FRAUD),
        "distance_from_last":  rng.exponential(scale=40,  size=N_FRAUD),
        "ratio_to_median":     rng.uniform(3.0, 10.0,     size=N_FRAUD),
        "is_foreign":          rng.choice([0, 1], size=N_FRAUD, p=[0.30, 0.70]),
        "is_online":           rng.choice([0, 1], size=N_FRAUD, p=[0.30, 0.70]),
        "Class": np.ones(N_FRAUD, dtype=int),
    }

def generate():
    df_normal = pd.DataFrame(make_normal())
    df_fraud  = pd.DataFrame(make_fraud())
    df = pd.concat([df_normal, df_fraud], ignore_index=True).sample(frac=1, random_state=SEED)

    # add transaction id & timestamp
    df.insert(0, "transaction_id", [f"TXN{str(i).zfill(5)}" for i in range(len(df))])
    base = pd.Timestamp("2024-01-01")
    df.insert(1, "timestamp", [
        base + pd.Timedelta(hours=int(h), minutes=rng.integers(0,60))
        for h in df["hour"]
    ])

    out = Path(__file__).parent.parent / "data" / "transactions.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[✓] Dataset saved → {out}  ({len(df)} rows, {df['Class'].sum()} fraud)")
    return df

if __name__ == "__main__":
    generate()
