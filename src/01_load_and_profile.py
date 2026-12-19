import pandas as pd
import duckdb

# 1. Load
df = pd.read_csv("data/raw/salesdaily.csv")

# 2. Quick profile
print("Shape:", df.shape)
print("\nColumns and types:\n", df.dtypes)
print("\nFirst 5 rows:\n", df.head())
print("\nMissing values:\n", df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# 3. Store in DuckDB
con = duckdb.connect("data/processed/sales.duckdb")
con.execute("CREATE OR REPLACE TABLE sales_daily AS SELECT * FROM df")

# 4. First SQL query
result = con.execute("""
    SELECT COUNT(*) AS total_rows,
           MIN(datum) AS first_date,
           MAX(datum) AS last_date
    FROM sales_daily
""").fetchall()
print("\nDuckDB check:", result)

con.close()