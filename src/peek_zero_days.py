import duckdb

con = duckdb.connect("data/processed/sales.duckdb", read_only=True)
print(con.execute("""
    SELECT date, weekday, N02BE
    FROM sales_clean WHERE N02BE = 0 ORDER BY date
""").fetchdf().to_string())
con.close()