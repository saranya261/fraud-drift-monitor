"""
run_experiment.py
-----------------
Compares three strategies month by month:

  A) STATIC     : train once on months 1-3, never touch again.
  B) MONITORED  : same start, but a drift alarm (PSI) triggers retraining.
  C) ORACLE     : retrain every single month (upper bound, expensive in real life).

Metric: PR-AUC (average precision). We use it instead of accuracy because fraud is
only 2% of data - a model that says "never fraud" gets 98% accuracy and is useless.

Run:  python run_experiment.py
Outputs: results/*.png and results/monthly_results.csv
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from drift import psi_table, ks_pvalue

# ---------------- settings you can play with ----------------
DATA_PATH = "data/transactions.csv"
TARGET = "is_fraud"
TIME_COL = "month"
NUMERIC = ["amount", "hour", "distance_from_home_km", "txn_count_24h"]
CATEGORICAL = ["merchant_category", "new_device"]
FEATURES = NUMERIC + CATEGORICAL
TRAIN_MONTHS = 3          # initial training window: months 1..3
PSI_ALARM = 0.10          # PSI above this on ANY feature => alarm (0.1 = standard "warning" level)
RETRAIN_WINDOW = 3        # when retraining, use the latest 3 months
# -------------------------------------------------------------


def train_model(df):
    model = HistGradientBoostingClassifier(
        max_depth=5, learning_rate=0.1, max_iter=150, random_state=0
    )
    model.fit(df[FEATURES], df[TARGET])
    return model


def score(model, df):
    return average_precision_score(df[TARGET], model.predict_proba(df[FEATURES])[:, 1])


def main():
    os.makedirs("results", exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    months = sorted(data[TIME_COL].unique())
    by_month = {m: data[data[TIME_COL] == m] for m in months}

    def window(end_month, size):
        return pd.concat([by_month[m] for m in range(max(1, end_month - size + 1), end_month + 1)])

    # ---- initial training (time-based, NOT random: we never train on the future) ----
    train_df = window(TRAIN_MONTHS, TRAIN_MONTHS)
    static_model = train_model(train_df)
    monitored_model = train_model(train_df)
    reference = train_df                      # what "normal" looked like when we trained

    rows, psi_rows, alarms, retrains = [], [], [], []

    for m in months[TRAIN_MONTHS:]:           # months 4..12 are the "live" months
        cur = by_month[m]

        # 1) score every strategy on this month
        oracle_model = train_model(window(m - 1, RETRAIN_WINDOW))   # trained on past only
        row = {
            "month": m,
            "static": score(static_model, cur),
            "monitored": score(monitored_model, cur),
            "oracle": score(oracle_model, cur),
            "fraud_rate": cur[TARGET].mean(),
        }

        # 2) drift check using ONLY features (no labels needed)
        psis = psi_table(reference, cur, NUMERIC, CATEGORICAL)
        worst_feature = max(psis, key=psis.get)
        row["max_psi"] = psis[worst_feature]
        row["worst_feature"] = worst_feature
        row["ks_p_amount"] = ks_pvalue(reference["amount"].values, cur["amount"].values)
        psi_rows.append({"month": m, **psis})

        # 3) alarm -> retrain monitored model on the latest data, reset reference
        if psis[worst_feature] > PSI_ALARM:
            alarms.append(int(m))
            new_train = window(m, RETRAIN_WINDOW)   # includes this month (labels assumed available by next month)
            monitored_model = train_model(new_train)
            reference = new_train
            retrains.append(m)
            row["alarm"] = True
        else:
            row["alarm"] = False
        rows.append(row)

    res = pd.DataFrame(rows)
    res.to_csv("results/monthly_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print(f"\nAlarm months: {alarms}")

    # ---------------- plot 1: the money graph ----------------
    plt.figure(figsize=(9, 5))
    plt.plot(res.month, res.static, "o-", color="crimson", label="Static model (never retrained)")
    plt.plot(res.month, res.monitored, "s-", color="navy", label="Monitored model (retrains on drift alarm)")
    plt.plot(res.month, res.oracle, "^--", color="gray", label="Retrain every month (upper bound)")
    for a in alarms:
        plt.axvline(a, color="orange", alpha=0.35)
    plt.axvspan(6.5, 9.5, color="yellow", alpha=0.15, label="Fraudsters changing tactics")
    plt.xlabel("Month"); plt.ylabel("PR-AUC (higher = better)")
    plt.title("Fraud model performance over time")
    plt.legend(loc="lower left"); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig("results/pr_auc_over_time.png", dpi=150); plt.close()

    # ---------------- plot 2: which feature drifted, when ----------------
    psi_df = pd.DataFrame(psi_rows).set_index("month")
    plt.figure(figsize=(8, 4.5))
    plt.imshow(psi_df.T.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.5)
    plt.colorbar(label="PSI (>0.2 = major drift)")
    plt.xticks(range(len(psi_df)), psi_df.index); plt.yticks(range(len(psi_df.columns)), psi_df.columns)
    plt.xlabel("Month"); plt.title("Feature drift (PSI vs. training data)")
    plt.tight_layout(); plt.savefig("results/psi_heatmap.png", dpi=150); plt.close()

    # ---------------- summary numbers for your resume ----------------
    late = res[res.month >= 10]
    print("\n=== Average PR-AUC in months 10-12 (after fraud pattern fully changed) ===")
    print(f"Static   : {late.static.mean():.3f}")
    print(f"Monitored: {late.monitored.mean():.3f}")
    print(f"Oracle   : {late.oracle.mean():.3f}")
    early = res[res.month <= 6]
    print(f"\nStatic model, months 4-6 (before drift): {early.static.mean():.3f}")


if __name__ == "__main__":
    main()
