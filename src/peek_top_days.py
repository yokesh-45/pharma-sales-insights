import duckdb

con = duckdb.connect("data/processed/sales.duckdb", read_only=True)
print("Top 5 days:")
print(con.execute("SELECT date, weekday, N02BE FROM sales_clean ORDER BY N02BE DESC LIMIT 5").fetchdf())
print("\nZero-sales days by month:")
print(con.execute("""
    SELECT Month, COUNT(*) AS zero_days
    FROM sales_clean WHERE N02BE = 0
    GROUP BY Month ORDER BY Month
""").fetchdf())
con.close()