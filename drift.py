"""
drift.py
--------
Two ways to measure "has the data changed?" WITHOUT needing fraud labels.
(Labels arrive late in real life - a fraud is confirmed days or weeks later -
 so feature-based drift detection is how teams notice problems early.)

1. PSI  (Population Stability Index)
     Split the old (reference) data into bins. Count how much of the NEW data
     falls into each bin. If the shares changed a lot, PSI is large.
        PSI = sum( (new% - old%) * ln(new% / old%) )
     Rule of thumb:  < 0.1 no change | 0.1-0.2 small change | > 0.2 big change

2. KS test (Kolmogorov-Smirnov)
     A statistical test: "could these two samples come from the same distribution?"
     Small p-value => they are different.
"""
import numpy as np
from scipy.stats import ks_2samp

EPS = 1e-6  # avoids log(0) / division by zero


def psi_numeric(reference, new, bins=10):
    """PSI for a numeric column. Bin edges come from the REFERENCE data's quantiles."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf            # catch values outside the old range
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    new_pct = np.histogram(new, edges)[0] / len(new)
    ref_pct, new_pct = ref_pct + EPS, new_pct + EPS
    return float(np.sum((new_pct - ref_pct) * np.log(new_pct / ref_pct)))


def psi_categorical(reference, new):
    """PSI for a categorical column: each category is its own bin."""
    cats = np.union1d(np.unique(reference), np.unique(new))
    ref_pct = np.array([(reference == c).mean() for c in cats]) + EPS
    new_pct = np.array([(new == c).mean() for c in cats]) + EPS
    return float(np.sum((new_pct - ref_pct) * np.log(new_pct / ref_pct)))


def ks_pvalue(reference, new):
    """p-value of the two-sample KS test (small => distributions differ)."""
    return float(ks_2samp(reference, new).pvalue)


def psi_table(ref_df, new_df, numeric_cols, categorical_cols):
    """PSI for every feature. Returns {feature: psi_value}."""
    out = {}
    for c in numeric_cols:
        out[c] = psi_numeric(ref_df[c].values, new_df[c].values)
    for c in categorical_cols:
        out[c] = psi_categorical(ref_df[c].values, new_df[c].values)
    return out
