import warnings
import duckdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

DB = "data/processed/sales.duckdb"
OUT = Path("reports/figures")
OUT.mkdir(parents=True, exist_ok=True)
K, P, Q = 6, 2, 2          # tuned parameters from Step 9
CONTAMINATION = 0.01       # assumption: ~1% of days are anomalous
WARMUP = 14                # first days of a state-space fit are unreliable

con = duckdb.connect(DB, read_only=True)
df = con.execute("SELECT date, weekday, N02BE FROM sales_clean ORDER BY date").fetchdf()
con.close()
s = df.set_index("date")["N02BE"].asfreq("D")
wk = df.set_index("date")["weekday"]


def make_exog(index, k):
    doy = np.asarray(index.dayofyear)
    cols = {}
    for i in range(1, k + 1):
        cols[f"sin{i}"] = np.sin(2 * np.pi * i * doy / 365.25)
        cols[f"cos{i}"] = np.cos(2 * np.pi * i * doy / 365.25)
    return pd.DataFrame(cols, index=index)


# 1. Expected value from the tuned model (one-step-ahead, in-sample)
model = SARIMAX(s, exog=make_exog(s.index, K), order=(P, 0, Q), trend="c").fit(disp=False)
expected = model.fittedvalues
act = s.iloc[WARMUP:]
exp = expected.iloc[WARMUP:]
resid = act - exp

# 2. Method A: robust z-score using median and MAD
med = resid.median()
mad = (resid - med).abs().median()
rz = 0.6745 * (resid - med) / mad
flag_mad = rz.abs() > 3.5

# 3. Method B: Isolation Forest on residual and its 7-day mean
feats = pd.DataFrame({"resid": resid, "resid_7d": resid.rolling(7, min_periods=1).mean()})


def iforest_flags(seed):
    iso = IsolationForest(n_estimators=300, contamination=CONTAMINATION, random_state=seed)
    return pd.Series(iso.fit_predict(feats) == -1, index=feats.index)


flag_if = iforest_flags(42)

# 4. Stability of Isolation Forest across 5 seeds
runs = [iforest_flags(sd) for sd in range(1, 6)]
always = int(np.logical_and.reduce([r.values for r in runs]).sum())
ever = int(np.logical_or.reduce([r.values for r in runs]).sum())

# 5. Combine results
out = pd.DataFrame({
    "weekday": wk.reindex(act.index),
    "actual": act.round(1),
    "expected": exp.round(1),
    "residual": resid.round(1),
    "robust_z": rz.round(1),
    "iforest": flag_if,
    "mad": flag_mad,
    "zero_day": act == 0,
})
flagged = out[out[["iforest", "mad", "zero_day"]].any(axis=1)]
flagged_sorted = flagged.reindex(flagged["residual"].abs().sort_values(ascending=False).index)

print(f"Days analysed: {len(out)} (first {WARMUP} days skipped)")
print(f"MAD flagged: {int(flag_mad.sum())} | IsolationForest flagged: {int(flag_if.sum())} "
      f"| flagged by both: {int((flag_mad & flag_if).sum())}")
print(f"IsolationForest stability over 5 seeds: {always} days flagged in all runs, "
      f"{ever} days flagged in at least one run")

print("\nTop flagged days (sorted by size of residual):")
print(flagged_sorted.head(25).to_string())

zeros = s[s == 0]
print(f"\nAll zero-sales days ({len(zeros)} total):")
print(pd.DataFrame({"weekday": wk.reindex(zeros.index)}).to_string())

flagged_sorted.to_csv("reports/anomalies_n02be.csv")

# 6. Plot
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.plot(act.index, act, color="lightgrey", linewidth=0.8, label="Actual")
ax.plot(exp.index, exp, color="tab:blue", linewidth=1, label="Expected (tuned SARIMAX)")
f = out[out["iforest"] | out["mad"]]
ax.scatter(f.index, f["actual"], color="red", s=18, label="Flagged (IForest or MAD)", zorder=3)
z = out[out["zero_day"]]
ax.scatter(z.index, z["actual"], color="purple", marker="x", s=25, label="Zero-sales day", zorder=3)
ax.set_title("N02BE anomalies")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "07_anomalies.png", dpi=150)
plt.close(fig)
print("\nSaved reports/figures/07_anomalies.png and reports/anomalies_n02be.csv")