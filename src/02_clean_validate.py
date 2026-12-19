import pandas as pd
import duckdb

RAW = "data/raw/salesdaily.csv"
DB = "data/processed/sales.duckdb"
REPORT = "reports/validation_report.md"
DRUGS = ["M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06"]

# 1. Load and parse dates (format is M/D/YYYY)
df = pd.read_csv(RAW)
df["date"] = pd.to_datetime(df["datum"], format="%m/%d/%Y")
df = df.rename(columns={"Weekday Name": "weekday"})
df = df.sort_values("date").reset_index(drop=True)

# 2. Validation checks
checks = []

def log(name, ok, detail):
    checks.append((name, "PASS" if ok else "FLAG", detail))

full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
missing_dates = full_range.difference(df["date"])
log("Date continuity", len(missing_dates) == 0,
    f"{df['date'].min().date()} to {df['date'].max().date()}; "
    f"rows={len(df)}, expected={len(full_range)}, missing days={len(missing_dates)}")

log("Duplicate dates", df["date"].duplicated().sum() == 0,
    f"{df['date'].duplicated().sum()} duplicates")
log("Year column matches date", (df["Year"] == df["date"].dt.year).all(), "")
log("Month column matches date", (df["Month"] == df["date"].dt.month).all(), "")
log("Weekday column matches date", (df["weekday"] == df["date"].dt.day_name()).all(), "")
log("Missing values", df[DRUGS].isna().sum().sum() == 0,
    f"{df[DRUGS].isna().sum().sum()} missing in drug columns")
log("Negative values", (df[DRUGS] < 0).sum().sum() == 0,
    f"{(df[DRUGS] < 0).sum().sum()} negative values")
log("Sample size", len(df) >= 730, f"{len(df)} daily rows (minimum 730 = 2 years)")

# Per-drug stats: zero-sales share and IQR outliers
rows = []
for d in DRUGS:
    q1, q3 = df[d].quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = ((df[d] < q1 - 1.5 * iqr) | (df[d] > q3 + 1.5 * iqr)).sum()
    rows.append({
        "drug": d,
        "mean": round(df[d].mean(), 2),
        "std": round(df[d].std(), 2),
        "zero_days_%": round((df[d] == 0).mean() * 100, 1),
        "iqr_outliers": int(outliers),
    })
stats = pd.DataFrame(rows)

# 3. Write report
lines = ["# Data Validation Report", "", "| Check | Result | Detail |", "|---|---|---|"]
for name, res, detail in checks:
    lines.append(f"| {name} | {res} | {detail} |")
lines += ["", "## Per-drug summary", "", stats.to_markdown(index=False)]
lines += ["", "Note: 'Hour' column dropped (aggregation artifact, not hour of day)."]
with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

for name, res, detail in checks:
    print(f"[{res}] {name}: {detail}")
print("\n", stats)

# 4. Save clean table to DuckDB
clean = df[["date", "Year", "Month", "weekday"] + DRUGS]
con = duckdb.connect(DB)
con.execute("CREATE OR REPLACE TABLE sales_clean AS SELECT * FROM clean")

print("\nDate range check:")
print(con.execute("SELECT MIN(date), MAX(date), COUNT(*) FROM sales_clean").fetchall())

print("\nRows and total N02BE per year:")
print(con.execute("""
    SELECT Year, COUNT(*) AS days, ROUND(SUM(N02BE), 1) AS total_N02BE
    FROM sales_clean GROUP BY Year ORDER BY Year
""").fetchdf())
con.close()