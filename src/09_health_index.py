import duckdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

DB = "data/processed/sales.duckdb"
OUT = Path("reports/figures")
OUT.mkdir(parents=True, exist_ok=True)
W = {"growth": 0.4, "stability": 0.3, "anomaly": 0.3}   # assumptions, not learned

# 1. Monthly aggregates (SQL)
con = duckdb.connect(DB, read_only=True)
monthly = con.execute("""
    SELECT date_trunc('month', date) AS month,
           COUNT(*) AS days,
           AVG(N02BE) AS avg_daily,
           STDDEV(N02BE) / AVG(N02BE) AS cv
    FROM sales_clean
    GROUP BY 1 ORDER BY 1
""").fetchdf()
con.close()
monthly["month"] = pd.to_datetime(monthly["month"])
monthly = monthly[monthly["days"] >= 25]          # drop the partial month (Oct 2019)

# 2. Anomaly days per month (from Step 10b output)
an = pd.read_csv("reports/anomalies_n02be_v2.csv", parse_dates=["date"])
an["month"] = an["date"].dt.to_period("M").dt.to_timestamp()
cnt = an.groupby("month").size().reset_index(name="anomaly_days")
monthly = monthly.merge(cnt, on="month", how="left").fillna({"anomaly_days": 0})
monthly["anomaly_rate"] = monthly["anomaly_days"] / monthly["days"]

# 3. Year-over-year growth (needs 12 months of history)
monthly = monthly.set_index("month")
monthly["yoy_growth_pct"] = (monthly["avg_daily"] / monthly["avg_daily"].shift(12) - 1) * 100
m = monthly.dropna(subset=["yoy_growth_pct"]).copy()

# 4. Component scores, 0-100 (higher = healthier)
m["growth_score"] = m["yoy_growth_pct"].rank(pct=True) * 100            # relative to own history
m["stability_score"] = 100 - m["cv"].rank(pct=True) * 100               # low variation is good
m["anomaly_score"] = 100 - 100 * (m["anomaly_rate"] / 0.10).clip(upper=1)

m["health_index"] = (W["growth"] * m["growth_score"]
                     + W["stability"] * m["stability_score"]
                     + W["anomaly"] * m["anomaly_score"]).round(1)
m["status"] = pd.cut(m["health_index"], [-1, 40, 70, 101],
                     labels=["At risk", "Watch", "Healthy"])

# 5. Sensitivity check: equal weights give a similar ranking?
equal = m[["growth_score", "stability_score", "anomaly_score"]].mean(axis=1)
print(f"Rank correlation with equal-weight index: "
      f"{m['health_index'].corr(equal, method='spearman'):.2f}")

cols = ["avg_daily", "yoy_growth_pct", "cv", "anomaly_days", "health_index", "status"]
print(f"\nMonths scored: {len(m)} ({m.index.min().date()} to {m.index.max().date()})")
print("\nLast 12 months:")
print(m[cols].tail(12).round(2).to_string())
print("\n5 lowest months:")
print(m[cols].sort_values("health_index").head(5).round(2).to_string())
print("\n5 highest months:")
print(m[cols].sort_values("health_index", ascending=False).head(5).round(2).to_string())
print("\nStatus counts:")
print(m["status"].value_counts().to_string())

# 6. Save for the Streamlit app
out = m.reset_index()
out["month"] = out["month"].dt.strftime("%Y-%m-%d")
out["status"] = out["status"].astype(str)
con = duckdb.connect(DB)
con.execute("CREATE OR REPLACE TABLE health_index AS SELECT * FROM out")
con.close()
out.to_csv("reports/health_index_n02be.csv", index=False)

# 7. Plot
fig, ax = plt.subplots(figsize=(12, 4))
ax.axhspan(70, 100, color="green", alpha=0.08)
ax.axhspan(40, 70, color="orange", alpha=0.08)
ax.axhspan(0, 40, color="red", alpha=0.08)
ax.plot(m.index, m["health_index"], marker="o", markersize=3)
ax.set_ylim(0, 100)
ax.set_title("N02BE Business Health Index (monthly)")
fig.tight_layout()
fig.savefig(OUT / "08_health_index.png", dpi=150)
plt.close(fig)
print("\nSaved health_index table in DuckDB, reports/health_index_n02be.csv, 08_health_index.png")