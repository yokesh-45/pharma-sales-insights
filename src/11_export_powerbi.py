"""
11_export_powerbi.py
Exports clean CSVs for the Power BI dashboard into reports/powerbi/.

Run from the project root (E:\\sales-insights-copilot):
    python src/11_export_powerbi.py            # all 8 drugs (a few minutes)
    python src/11_export_powerbi.py --quick    # N02BE only (fast test)

Uses the SAME forecast model as app.py (SARIMAX, K,P,Q = 6,2,2 + holiday flag),
so Power BI numbers match the Streamlit app.

Inputs : data/processed/sales.duckdb (tables sales_clean, health_index)
         reports/anomalies_n02be_v2.csv
Outputs: reports/powerbi/
         sales_long.csv, dim_drug.csv, forecast.csv, backtest_metrics.csv,
         anomalies.csv, health_index.csv
"""
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from dateutil.easter import easter, EASTER_ORTHODOX
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

DB = "data/processed/sales.duckdb"
ANOMALY_CSV = "reports/anomalies_n02be_v2.csv"
OUT = Path("reports/powerbi")
OUT.mkdir(parents=True, exist_ok=True)

K, P, Q = 6, 2, 2
HOLD = 60       # backtest window (last 60 days), same as app.py
HORIZON = 60    # future forecast days

DRUG_LABELS = {
    "N02BE": "N02BE (paracetamol type)",
    "M01AB": "M01AB (diclofenac type)",
    "M01AE": "M01AE (ibuprofen type)",
    "N02BA": "N02BA (aspirin type)",
    "N05B": "N05B (anxiolytics)",
    "N05C": "N05C (hypnotics, sedatives)",
    "R03": "R03 (airway disease drugs)",
    "R06": "R06 (antihistamines)",
}
DRUGS = list(DRUG_LABELS)
QUICK = "--quick" in sys.argv

# Same holiday calendar as app.py (inferred from N02BE zero-sales days)
EASTER_DAYS = {pd.Timestamp(easter(y, EASTER_ORTHODOX)) for y in range(2014, 2021)}
FIXED = {(1, 1), (1, 7), (12, 19)}


def make_exog(index):
    doy = np.asarray(index.dayofyear)
    cols = {}
    for i in range(1, K + 1):
        cols[f"sin{i}"] = np.sin(2 * np.pi * i * doy / 365.25)
        cols[f"cos{i}"] = np.cos(2 * np.pi * i * doy / 365.25)
    fixed = np.array([(m, d) in FIXED for m, d in zip(index.month, index.day)])
    easter_flag = np.array([t in EASTER_DAYS for t in index])
    cols["holiday"] = (fixed | easter_flag).astype(float)
    return pd.DataFrame(cols, index=index)


def wape(y, yhat):
    denom = np.abs(y).sum()
    return float(np.abs(y - yhat).sum() / denom * 100) if denom else np.nan


# ------------------------------------------------------------------ load
con = duckdb.connect(DB, read_only=True)
sales = con.execute("SELECT * FROM sales_clean ORDER BY date").fetchdf()
health = con.execute("SELECT * FROM health_index ORDER BY month").fetchdf()
con.close()
sales["date"] = pd.to_datetime(sales["date"])

# ------------------------------------------------------------------ 1. sales_long
long = sales.melt(id_vars=["date"], value_vars=DRUGS, var_name="drug", value_name="sales")
long["year"] = long["date"].dt.year
long["month"] = long["date"].dt.month
long["month_name"] = long["date"].dt.strftime("%b")
long["weekday"] = long["date"].dt.day_name()
long["is_zero"] = (long["sales"] == 0).astype(int)
long = long.sort_values(["drug", "date"])
long.to_csv(OUT / "sales_long.csv", index=False, date_format="%Y-%m-%d")
print(f"sales_long.csv: {len(long):,} rows (expect days x 8 drugs)")

# ------------------------------------------------------------------ 2. dim_drug
pd.DataFrame({"drug": DRUGS, "label": [DRUG_LABELS[d] for d in DRUGS],
              "has_anomaly_and_health": [int(d == "N02BE") for d in DRUGS]}
             ).to_csv(OUT / "dim_drug.csv", index=False)

# ------------------------------------------------------------------ 3. forecast + metrics
fc_rows, metric_rows = [], []
for drug in (["N02BE"] if QUICK else DRUGS):
    print(f"Fitting {drug} ...")
    s = sales.set_index("date")[drug].asfreq("D")

    # Final model on all data -> future forecast
    res = SARIMAX(s, exog=make_exog(s.index), order=(P, 0, Q), trend="c").fit(disp=False)
    future = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    fc = res.get_forecast(HORIZON, exog=make_exog(future))
    pred = fc.predicted_mean.clip(lower=0)
    ci = fc.conf_int().clip(lower=0)
    fc_rows.append(pd.DataFrame({
        "drug": drug, "date": future, "kind": "Future", "actual": np.nan,
        "predicted": pred.values, "naive": np.nan,
        "lower": ci.iloc[:, 0].values, "upper": ci.iloc[:, 1].values}))

    # Backtest: hold out last 60 days
    train, test = s[:-HOLD], s[-HOLD:]
    bt = SARIMAX(train, exog=make_exog(train.index), order=(P, 0, Q), trend="c").fit(disp=False)
    bfc = bt.get_forecast(HOLD, exog=make_exog(test.index))
    bpred = bfc.predicted_mean.clip(lower=0)
    bci = bfc.conf_int().clip(lower=0)
    naive = s.shift(364).loc[test.index]
    fc_rows.append(pd.DataFrame({
        "drug": drug, "date": test.index, "kind": "Backtest", "actual": test.values,
        "predicted": bpred.values, "naive": naive.values,
        "lower": bci.iloc[:, 0].values, "upper": bci.iloc[:, 1].values}))

    m_w, n_w = wape(test, bpred), wape(test, naive)
    zero_share = float((s == 0).mean() * 100)
    if zero_share > 20 or m_w >= n_w:
        reliability = "Low (indicative only)"
    else:
        reliability = "OK"
    metric_rows.append({"drug": drug, "model_wape": round(m_w, 1), "naive_wape": round(n_w, 1),
                        "beats_naive": int(m_w < n_w), "zero_share_pct": round(zero_share, 1),
                        "reliability": reliability})

forecast = pd.concat(fc_rows, ignore_index=True)
forecast.round(2).to_csv(OUT / "forecast.csv", index=False, date_format="%Y-%m-%d")
pd.DataFrame(metric_rows).to_csv(OUT / "backtest_metrics.csv", index=False)
print("forecast.csv and backtest_metrics.csv saved")

# ------------------------------------------------------------------ 4. anomalies (N02BE)
an = pd.read_csv(ANOMALY_CSV, parse_dates=["date"])
an.insert(1, "drug", "N02BE")
for c in ("iforest", "mad", "zero_day"):
    if c in an.columns:
        an[c] = an[c].astype(str).str.lower().eq("true").astype(int)
if {"iforest", "mad"} <= set(an.columns):
    an["both_methods"] = ((an["iforest"] == 1) & (an["mad"] == 1)).astype(int)
an["year"] = an["date"].dt.year
an.to_csv(OUT / "anomalies.csv", index=False, date_format="%Y-%m-%d")
print(f"anomalies.csv: {len(an)} rows")

# ------------------------------------------------------------------ 5. health index (N02BE)
health["month"] = pd.to_datetime(health["month"])
health["drug"] = "N02BE"
health["status_order"] = health["status"].map({"At risk": 1, "Watch": 2, "Healthy": 3})
health.to_csv(OUT / "health_index.csv", index=False, date_format="%Y-%m-%d")
print(f"health_index.csv: {len(health)} rows")

print(f"\nDone. Files in {OUT.resolve()}")
