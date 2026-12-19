import warnings
import duckdb
import numpy as np
import pandas as pd
from dateutil.easter import easter, EASTER_ORTHODOX
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

DB = "data/processed/sales.duckdb"
K, P, Q = 6, 2, 2   # tuned in Step 9
HOLDOUT = 60
WARMUP = 14

con = duckdb.connect(DB, read_only=True)
df = con.execute("SELECT date, weekday, N02BE FROM sales_clean ORDER BY date").fetchdf()
con.close()
s = df.set_index("date")["N02BE"].asfreq("D")
wk = df.set_index("date")["weekday"]

# Rule-based holiday calendar (all rules visible in 2014-2018 zero-sales days)
EASTER_DAYS = {pd.Timestamp(easter(y, EASTER_ORTHODOX)) for y in range(2014, 2021)}
FIXED = {(1, 1), (1, 7), (12, 19)}


def is_holiday(index):
    fixed = np.array([(m, d) in FIXED for m, d in zip(index.month, index.day)])
    easter_flag = np.array([t in EASTER_DAYS for t in index])
    return (fixed | easter_flag).astype(float)


def make_exog(index, holiday):
    doy = np.asarray(index.dayofyear)
    cols = {}
    for i in range(1, K + 1):
        cols[f"sin{i}"] = np.sin(2 * np.pi * i * doy / 365.25)
        cols[f"cos{i}"] = np.cos(2 * np.pi * i * doy / 365.25)
    if holiday:
        cols["holiday"] = is_holiday(index)
    return pd.DataFrame(cols, index=index)


def wape(y, yhat):
    return float(np.abs(y - yhat).sum() / np.abs(y).sum() * 100)


def eval_window(end, holiday):
    test = s[: pd.Timestamp(end)].iloc[-HOLDOUT:]
    train = s[: test.index[0] - pd.Timedelta(days=1)]
    m = SARIMAX(train, exog=make_exog(train.index, holiday),
                order=(P, 0, Q), trend="c").fit(disp=False)
    pred = m.get_forecast(HOLDOUT, exog=make_exog(test.index, holiday)).predicted_mean
    return wape(test, pred.clip(lower=0)), wape(test, s.shift(364).loc[test.index]), \
        int(is_holiday(test.index).sum())


# Part 1: holiday windows (Dec 2 - Jan 31), a different season than before
rows = []
for end in ["2017-01-31", "2018-01-31", "2019-01-31"]:
    no_h, naive, n_hol = eval_window(end, holiday=False)
    with_h, _, _ = eval_window(end, holiday=True)
    rows.append({"window_end": end, "holiday_days": n_hol,
                 "seasonal_naive": round(naive, 1),
                 "fourier_no_holiday": round(no_h, 1),
                 "fourier_with_holiday": round(with_h, 1)})
print("WAPE % on Dec-Jan windows (lower is better):")
print(pd.DataFrame(rows).to_string(index=False))

# Part 2: anomaly detection again, now with holiday effect in the model
model = SARIMAX(s, exog=make_exog(s.index, True), order=(P, 0, Q), trend="c").fit(disp=False)
print(f"\nHoliday coefficient: {model.params['holiday']:.1f} "
      f"(p-value {model.pvalues['holiday']:.4f})")

act = s.iloc[WARMUP:]
resid = act - model.fittedvalues.iloc[WARMUP:]
med = resid.median()
mad = (resid - med).abs().median()
rz = 0.6745 * (resid - med) / mad
flag_mad = rz.abs() > 3.5

feats = pd.DataFrame({"resid": resid, "resid_7d": resid.rolling(7, min_periods=1).mean()})
runs = []
for seed in range(1, 6):
    iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=seed)
    runs.append(pd.Series(iso.fit_predict(feats) == -1, index=feats.index))
always = int(np.logical_and.reduce([r.values for r in runs]).sum())
ever = int(np.logical_or.reduce([r.values for r in runs]).sum())
flag_if = runs[0]

print(f"\nMAD flagged: {int(flag_mad.sum())} | IForest flagged: {int(flag_if.sum())} "
      f"| both: {int((flag_mad & flag_if).sum())}")
print(f"IForest stability: {always} days in all 5 runs, {ever} in at least one")

out = pd.DataFrame({"weekday": wk.reindex(act.index), "actual": act.round(1),
                    "expected": model.fittedvalues.iloc[WARMUP:].round(1),
                    "residual": resid.round(1), "robust_z": rz.round(1),
                    "iforest": flag_if, "mad": flag_mad})
flagged = out[out["iforest"] | out["mad"]]
flagged = flagged.reindex(flagged["residual"].abs().sort_values(ascending=False).index)
print("\nTop remaining flagged days:")
print(flagged.head(15).to_string())

zeros = s[s == 0]
on_cal = is_holiday(zeros.index).astype(bool)
print(f"\nZero days on the holiday calendar: {int(on_cal.sum())} of {len(zeros)}")
print("Zero days NOT explained by the calendar:")
print(pd.DataFrame({"weekday": wk.reindex(zeros.index[~on_cal])}).to_string())

flagged.to_csv("reports/anomalies_n02be_v2.csv")