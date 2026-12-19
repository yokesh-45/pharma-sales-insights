import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DB = "data/processed/sales.duckdb"
OUT = Path("reports/figures")
OUT.mkdir(parents=True, exist_ok=True)
DRUGS = ["M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06"]

con = duckdb.connect(DB, read_only=True)
df = con.execute("SELECT * FROM sales_clean ORDER BY date").fetchdf()

# Chart 1: N02BE trend with 30-day rolling average
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(df["date"], df["N02BE"], alpha=0.3, label="Daily")
ax.plot(df["date"], df["N02BE"].rolling(30).mean(), label="30-day average")
ax.set_title("N02BE daily sales and trend")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "01_n02be_trend.png", dpi=150)
plt.close(fig)

# Chart 2: Monthly seasonality (SQL), indexed so 1.0 = average month
monthly = con.execute("""
    SELECT Month,
           AVG(N02BE) AS N02BE, AVG(R03) AS R03,
           AVG(R06) AS R06, AVG(M01AE) AS M01AE
    FROM sales_clean GROUP BY Month ORDER BY Month
""").fetchdf().set_index("Month")
monthly = monthly / monthly.mean()
fig, ax = plt.subplots(figsize=(10, 4))
monthly.plot(ax=ax, marker="o")
ax.axhline(1, color="grey", linestyle="--", linewidth=1)
ax.set_title("Monthly seasonality (1.0 = average month)")
ax.set_xticks(range(1, 13))
fig.tight_layout()
fig.savefig(OUT / "02_monthly_seasonality.png", dpi=150)
plt.close(fig)

# Chart 3: Weekday pattern for N02BE
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
fig, ax = plt.subplots(figsize=(10, 4))
sns.boxplot(data=df, x="weekday", y="N02BE", order=order, ax=ax)
ax.set_title("N02BE by weekday")
fig.tight_layout()
fig.savefig(OUT / "03_weekday_pattern.png", dpi=150)
plt.close(fig)

# Chart 4: Correlation between drug categories
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(df[DRUGS].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation between drug categories")
fig.tight_layout()
fig.savefig(OUT / "04_correlation.png", dpi=150)
plt.close(fig)

# Quick numbers
print("Average N02BE by weekday:")
print(df.groupby("weekday")["N02BE"].mean().reindex(order).round(1))
print("\nAverage daily N02BE by year:")
print(df.groupby("Year")["N02BE"].mean().round(1))

con.close()
print("\nCharts saved in reports/figures")