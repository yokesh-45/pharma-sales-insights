"""Read-only SQL guard for LLM-generated SQL.

Layer 1 (this file, text checks): one SELECT/WITH statement, no comments, no quoted
identifiers, no dangerous keywords, forced row limit, timeout.
Layer 2 (the real protection): queries run on an in-memory sandbox that holds copies of
two tables only, with external file access disabled and the configuration locked.
"""
import re
import threading
from pathlib import Path

import duckdb

ALLOWED_TABLES = ("sales_clean", "health_index")
MAX_ROWS = 200
TIMEOUT_S = 5

FORBIDDEN = {
    "insert", "update", "delete", "drop", "create", "alter", "attach", "detach",
    "copy", "export", "import", "pragma", "install", "load", "call", "set",
    "truncate", "merge", "vacuum", "checkpoint", "begin", "commit", "rollback",
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_text",
    "read_blob", "glob", "parquet_scan", "sniff_csv",
}


class UnsafeSQL(ValueError):
    """Raised when a query is rejected by the guard."""


def validate(sql: str) -> str:
    """Return the cleaned query, or raise UnsafeSQL."""
    if not sql or not sql.strip():
        raise UnsafeSQL("Empty query.")
    q = sql.strip()
    if q.endswith(";"):
        q = q[:-1].rstrip()
    if ";" in q:
        raise UnsafeSQL("Only one statement is allowed.")
    if "--" in q or "/*" in q or "*/" in q:
        raise UnsafeSQL("Comments are not allowed.")
    if '"' in q or "`" in q:
        raise UnsafeSQL("Quoted identifiers are not allowed.")

    no_literals = re.sub(r"'(?:[^']|'')*'", "''", q)   # keywords inside text values are fine
    lowered = no_literals.lower()
    if not re.match(r"^(select|with)\b", lowered):
        raise UnsafeSQL("Only SELECT queries are allowed.")
    bad = sorted(set(re.findall(r"[a-z_][a-z0-9_]*", lowered)) & FORBIDDEN)
    if bad:
        raise UnsafeSQL(f"Forbidden keyword(s): {', '.join(bad)}")
    return q


def open_sandbox(db_path) -> duckdb.DuckDBPyConnection:
    """In-memory copy of the allowed tables, with no file access."""
    src = duckdb.connect(str(Path(db_path)), read_only=True)
    frames = {t: src.execute(f"SELECT * FROM {t}").fetchdf() for t in ALLOWED_TABLES}
    src.close()

    con = duckdb.connect(":memory:")
    for name, frame in frames.items():
        con.register("tmp_frame", frame)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp_frame")
        con.unregister("tmp_frame")
    con.execute("SET enable_external_access=false")
    con.execute("SET lock_configuration=true")
    return con


def run_safe(con, sql: str):
    """Validate, add a row limit, run with a timeout. Returns (cleaned_sql, DataFrame)."""
    q = validate(sql)
    wrapped = f"SELECT * FROM ({q}) AS q LIMIT {MAX_ROWS}"
    timer = threading.Timer(TIMEOUT_S, con.interrupt)
    timer.start()
    try:
        return q, con.execute(wrapped).fetchdf()
    finally:
        timer.cancel()