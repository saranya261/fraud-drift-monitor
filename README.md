# Fraud Model Drift Monitor

A fraud-detection model is trained once, but fraudsters keep changing tactics. This project shows **how a model silently decays over time** and builds a **label-free drift alarm** that triggers retraining.

![PR-AUC over time](results/pr_auc_over_time.png)

## What it does

1. Generates 12 months of synthetic payment transactions (2% fraud). From month 7, fraudsters gradually switch tactics: big night-time transactions on new devices become small daytime ones in a new merchant category.
2. Trains a gradient-boosting model on **months 1-3 only** (time-based split, never random).
3. Compares three strategies on each later month:
   - **Static**: never retrained
   - **Monitored**: retrains when the drift alarm fires
   - **Oracle**: retrained every month (upper bound)
4. Detects drift with **PSI** (Population Stability Index) on the features, so no fraud labels are needed. Labels arrive days or weeks late in real life, but features are available instantly.

## Results (synthetic data, seed 42)

| Strategy | PR-AUC, months 4-6 (before drift) | PR-AUC, months 10-12 (after drift) |
|---|---|---|
| Static | 0.994 | 0.019 |
| Monitored | 0.994 | 0.222 |
| Retrain monthly (upper bound) | 0.992 | 0.307 |

- The alarm fired in **month 7**, the first month the fraud pattern changed, with **no false alarms** in months 4-6.
- The static model fell to roughly the 2% random-guess level (fraud rate = 0.02).
- **Caveats (be upfront about these):** the data is synthetic, so the 0.994 baseline is unrealistically clean. The point is the *relative* behavior, not the absolute numbers. Run on real data (below) before quoting numbers.

## How to run

```bash
pip install -r requirements.txt
python generate_data.py       # creates data/transactions.csv
python run_experiment.py      # prints results, saves graphs to results/
```

## Using real data (do this to make the project resume-ready)

Download the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) data from Kaggle (free account). Then in `run_experiment.py`:

1. Merge `train_transaction.csv` with `train_identity.csv` on `TransactionID`.
2. Create a `month` column from `TransactionDT` (seconds since a reference point): `df["month"] = (df["TransactionDT"] // (30*24*3600)) + 1`.
3. Set `TARGET = "isFraud"` and choose features, e.g. `NUMERIC = ["TransactionAmt", "C1", "C2", "D1"]` and `CATEGORICAL = ["ProductCD", "card4", "card6"]` (label-encode categoricals first).
4. Rerun. Real drift will be messier, so tune `PSI_ALARM` and say honestly what you saw.

## Key concepts (learn these, then explain them in your own words)

- **Concept drift vs. data drift:** data drift = input features change; concept drift = the relationship between features and fraud changes. Here both happen.
- **PSI:** compares how data is spread across bins in old vs. new data. Below 0.1 is stable, 0.1-0.2 is a warning, above 0.2 is major.
- **PR-AUC, not accuracy:** with 2% fraud, a model that always says "not fraud" gets 98% accuracy and catches nothing.
- **Time-based split:** real models predict the future, so train on the past and test on later months. A random split leaks future patterns and inflates scores.

## Interview questions you should be able to answer

1. *Why does the model fail after month 6?* Fraud behavior changed, and the model learned only the old pattern.
2. *Why PSI instead of just watching accuracy?* Labels arrive late, so performance can't be measured in time, but features can.
3. *Why did the monitored model not match the monthly-retrained one?* It retrained once, at month 7, when only part of the new fraud pattern existed. After that, PSI against the new reference stayed below the threshold even though fraud kept evolving. A real system would also retrain on a schedule or monitor prediction scores.
4. *Why PR-AUC?* See above.
5. *What would you do differently in production?* Monitor prediction score distribution, add delayed-label performance tracking, retrain on a schedule as a backstop, and validate thresholds on historical drift events.

## Honest limitations

- Synthetic data with a hand-designed drift; real drift is less clean.
- The PSI threshold (0.10) is a standard rule of thumb, not tuned to a real fraud system.
- The retraining assumes labels for the alarm month are available by the time of retraining.
- One run, one random seed. Variance across seeds wasn't measured.

## Ideas to extend it

- Add a KS-test alarm alongside PSI (helper already in `drift.py`).
- Monitor the model's **prediction score** distribution as a second alarm.
- Compare a rolling-window retrain against an expanding-window retrain.
- Wrap it in a Streamlit dashboard with a slider for the PSI threshold.

## Files

| File | Purpose |
|---|---|
| `generate_data.py` | Synthetic transactions with built-in drift |
| `drift.py` | PSI and KS-test functions |
| `run_experiment.py` | Trains models, runs the alarm, makes the graphs |
