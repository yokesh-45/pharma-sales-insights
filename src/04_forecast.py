import duckdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

DB = "data/processed/sales.duckdb"
OUT = Path("reports/figures")
OUT.mkdir(parents=True, exist_ok=True)
HOLDOUT = 60  # last 60 days used for testing

# 1. Load N02BE as a daily series
con = duckdb.connect(DB, read_only=True)
df = con.execute("SELECT date, N02BE FROM sales_clean ORDER BY date").fetchdf()
con.close()
s = df.set_index("date")["N02BE"].asfreq("D")

# 2. Stationarity test (ADF)
adf_stat, p_value, *_ = adfuller(s)
print(f"ADF statistic = {adf_stat:.3f}, p-value = {p_value:.4f}")
print("-> Stationary" if p_value < 0.05 else "-> Not stationary (differencing needed)")

# 3. Train/test split (time-based, never random)
train, test = s[:-HOLDOUT], s[-HOLDOUT:]

# 4. Baseline: repeat the last 7 days of training data
last_week = train[-7:].values
naive = pd.Series(np.tile(last_week, HOLDOUT // 7 + 1)[:HOLDOUT], index=test.index)

# 5. SARIMAX with weekly seasonality
model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
                enforce_stationarity=False, enforce_invertibility=False)
res = model.fit(disp=False)
fc = res.get_forecast(HOLDOUT)
pred = fc.predicted_mean
ci = fc.conf_int()

# 6. Metrics (WAPE instead of MAPE because some days have zero sales)
def metrics(y, yhat):
    err = y - yhat
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    wape = np.abs(err).sum() / np.abs(y).sum() * 100
    return round(mae, 2), round(rmse, 2), round(wape, 1)

print("\nHoldout metrics (MAE, RMSE, WAPE %)")
print("Baseline (last week repeated):", metrics(test, naive))
print("SARIMAX:                      ", metrics(test, pred))

# 7. Residual check (Ljung-Box: p > 0.05 means no leftover pattern)
lb = acorr_ljungbox(res.resid[14:], lags=[14])
print(f"\nLjung-Box p-value (lag 14): {lb['lb_pvalue'].iloc[0]:.4f}")

# 8. Plot
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(train[-120:], label="Train (last 120 days)", color="grey")
ax.plot(test, label="Actual", color="black")
ax.plot(pred, label="SARIMAX", color="tab:blue")
ax.plot(naive, label="Baseline", color="tab:orange", linestyle="--", alpha=0.7)
ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], alpha=0.2, color="tab:blue")
ax.set_title("N02BE forecast vs actual (last 60 days)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "05_forecast.png", dpi=150)
plt.close(fig)
print("\nSaved reports/figures/05_forecast.png")