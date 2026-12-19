import warnings
import duckdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings("ignore")

DB = "data/processed/sales.duckdb"
OUT = Path("reports/figures")
OUT.mkdir(parents=True, exist_ok=True)
HOLDOUT = 60
K = 3  # number of yearly Fourier pairs

con = duckdb.connect(DB, read_only=True)
df = con.execute("SELECT date, N02BE FROM sales_clean ORDER BY date").fetchdf()
con.close()
s = df.set_index("date")["N02BE"].asfreq("D")


def make_exog(index):
    doy = np.asarray(index.dayofyear)
    cols = {}
    for k in range(1, K + 1):
        cols[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        cols[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    cols["weekend"] = (np.asarray(index.dayofweek) >= 5).astype(float)
    return pd.DataFrame(cols, index=index)


def metrics(y, yhat):
    err = y - yhat
    mae = float(np.mean(np.abs(err)))
    wape = float(np.abs(err).sum() / np.abs(y).sum() * 100)
    return round(mae, 2), round(wape, 1)


def run_window(end):
    test = s[:end].iloc[-HOLDOUT:]
    train = s[: test.index[0] - pd.Timedelta(days=1)]

    # Baseline: same weekday, 364 days earlier
    seasonal_naive = s.shift(364).loc[test.index]

    # Model 1: weekly seasonality only (previous model)
    m1 = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
                 enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    p1 = m1.get_forecast(HOLDOUT).predicted_mean.clip(lower=0)

    # Model 2: yearly Fourier terms + weekend flag (series is stationary, so d=0)
    m2 = SARIMAX(train, exog=make_exog(train.index), order=(1, 0, 1),
                 trend="c").fit(disp=False)
    fc2 = m2.get_forecast(HOLDOUT, exog=make_exog(test.index))
    p2 = fc2.predicted_mean.clip(lower=0)
    return test, seasonal_naive, p1, p2, fc2.conf_int().clip(lower=0), m2


rows = []
windows = [("2017", "2017-10-08"), ("2018", "2018-10-08"), ("2019", "2019-10-08")]
for label, end in windows:
    print(f"Fitting window ending {end} ...")
    test, sn, p1, p2, ci, m2 = run_window(pd.Timestamp(end))
    for name, pred in [("Seasonal naive (364d)", sn),
                       ("SARIMAX weekly", p1),
                       ("SARIMAX + yearly Fourier", p2)]:
        mae, wape = metrics(test, pred)
        rows.append({"window": label, "model": name, "MAE": mae, "WAPE %": wape})

res = pd.DataFrame(rows)
print("\nWAPE % (lower is better):")
print(res.pivot(index="window", columns="model", values="WAPE %"))
print("\nMAE (lower is better):")
print(res.pivot(index="window", columns="model", values="MAE"))

# Residual check for the latest window (Fourier model)
lb = acorr_ljungbox(m2.resid[14:], lags=[14])
print(f"\nLjung-Box p-value (lag 14), Fourier model: {lb['lb_pvalue'].iloc[0]:.4f}")

# Plot the latest window
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(test, label="Actual", color="black")
ax.plot(sn, label="Seasonal naive (364d)", color="tab:orange", linestyle="--")
ax.plot(p1, label="SARIMAX weekly", color="tab:green", alpha=0.7)
ax.plot(p2, label="SARIMAX + yearly Fourier", color="tab:blue")
ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], alpha=0.15, color="tab:blue")
ax.set_title("N02BE forecast comparison (latest 60 days)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "06_forecast_v2.png", dpi=150)
plt.close(fig)
print("\nSaved reports/figures/06_forecast_v2.png")