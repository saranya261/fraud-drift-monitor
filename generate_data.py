"""
generate_data.py
----------------
Creates a fake-but-realistic payments dataset covering 12 months.

THE STORY (this is what the project demonstrates):
  * Months 1-6 : fraudsters use pattern A  -> big amounts, at night, on new devices.
  * Months 7-9 : fraudsters slowly switch to pattern B -> small amounts, daytime,
                 a new merchant category (7) that barely existed before.
  * Month 7+   : normal customers also change a little (prices rise, category 7 grows).

A model trained on months 1-3 only knows pattern A, so it slowly goes blind.
Run:  python generate_data.py   ->  creates data/transactions.csv
"""
import numpy as np
import pandas as pd
import os

SEED = 42
N_PER_MONTH = 20_000       # transactions per month
FRAUD_RATE = 0.02          # 2% fraud (imbalanced, like real life)
DRIFT_START = 6            # fraud pattern starts changing after month 6
DRIFT_LENGTH = 3           # takes 3 months to fully switch


def make_legit(n, month, rng):
    """Normal customers. Slight drift after DRIFT_START (inflation + new merchant type)."""
    inflation = 0.0 if month <= DRIFT_START else 0.25
    cat_probs = np.array([0.22, 0.18, 0.15, 0.14, 0.12, 0.10, 0.08, 0.01])
    if month > DRIFT_START:                       # category 7 becomes more popular
        cat_probs[7] = 0.08
        cat_probs[0] -= 0.07
    cat_probs = cat_probs / cat_probs.sum()
    hours = np.clip(rng.normal(14, 5, n), 0, 23).astype(int)
    return pd.DataFrame({
        "amount": rng.lognormal(3.5 + inflation, 1.0, n),
        "hour": hours,
        "merchant_category": rng.choice(8, n, p=cat_probs),
        "new_device": rng.binomial(1, 0.05, n),
        "distance_from_home_km": rng.lognormal(1.5, 1.0, n),
        "txn_count_24h": rng.poisson(2, n),
        "is_fraud": 0,
    })


def make_fraud(n, month, rng):
    """Fraudsters. Gradually blend from pattern A (old) to pattern B (new)."""
    w = np.clip((month - DRIFT_START) / DRIFT_LENGTH, 0, 1)   # 0 = all old, 1 = all new
    use_new = rng.random(n) < w                                # per-transaction coin flip

    # pattern A (old): big, night, new device, far away, bursts of transactions
    a_amount = rng.lognormal(5.0, 0.8, n)
    a_hour = rng.choice([0, 1, 2, 3, 4, 23], n)
    a_cat = rng.choice([2, 3, 5], n)
    a_dev = rng.binomial(1, 0.6, n)
    a_dist = rng.lognormal(4.0, 0.8, n)
    a_cnt = rng.poisson(6, n)

    # pattern B (new): looks much more like a normal customer
    b_amount = rng.lognormal(3.6, 0.9, n)
    b_hour = np.clip(rng.normal(14, 4, n), 0, 23).astype(int)
    b_cat = rng.choice([7, 7, 7, 1], n)
    b_dev = rng.binomial(1, 0.15, n)
    b_dist = rng.lognormal(2.0, 0.9, n)
    b_cnt = rng.poisson(3, n)

    pick = lambda a, b: np.where(use_new, b, a)
    return pd.DataFrame({
        "amount": pick(a_amount, b_amount),
        "hour": pick(a_hour, b_hour),
        "merchant_category": pick(a_cat, b_cat),
        "new_device": pick(a_dev, b_dev),
        "distance_from_home_km": pick(a_dist, b_dist),
        "txn_count_24h": pick(a_cnt, b_cnt),
        "is_fraud": 1,
    })


def main():
    rng = np.random.default_rng(SEED)
    frames = []
    for month in range(1, 13):
        n_fraud = int(N_PER_MONTH * FRAUD_RATE)
        df = pd.concat([make_legit(N_PER_MONTH - n_fraud, month, rng),
                        make_fraud(n_fraud, month, rng)], ignore_index=True)
        df["month"] = month
        frames.append(df.sample(frac=1, random_state=month))   # shuffle within month
    data = pd.concat(frames, ignore_index=True)
    os.makedirs("data", exist_ok=True)
    data.to_csv("data/transactions.csv", index=False)
    print(f"Saved {len(data):,} rows to data/transactions.csv")
    print(data.groupby("month")["is_fraud"].mean().round(4).to_string())


if __name__ == "__main__":
    main()
