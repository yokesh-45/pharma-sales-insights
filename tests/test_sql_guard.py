import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from sql_guard import UnsafeSQL, open_sandbox, run_safe, validate  # noqa: E402

DB = ROOT / "data" / "processed" / "sales.duckdb"

GOOD = [
    "SELECT * FROM sales_clean LIMIT 5",
    "SELECT Year, AVG(N02BE) AS avg_n02be FROM sales_clean GROUP BY Year ORDER BY Year;",
    "WITH m AS (SELECT Month, AVG(R06) AS r FROM sales_clean GROUP BY Month) "
    "SELECT * FROM m ORDER BY r DESC",
]

BAD = [
    "",
    "DROP TABLE sales_clean",
    "DELETE FROM sales_clean",
    "UPDATE sales_clean SET N02BE = 0",
    "SELECT 1; DROP TABLE sales_clean",
    "SELECT * FROM sales_clean -- harmless",
    "SELECT * FROM read_csv('data/raw/salesdaily.csv')",
    "ATTACH 'x.db' AS x",
    "COPY sales_clean TO 'out.csv'",
    "PRAGMA database_list",
    'SELECT * FROM "sales_clean"',
]


@pytest.fixture(scope="module")
def con():
    return open_sandbox(DB)


@pytest.mark.parametrize("sql", GOOD)
def test_good_queries_run(con, sql):
    _, df = run_safe(con, sql)
    assert len(df) > 0


@pytest.mark.parametrize("sql", BAD)
def test_bad_queries_are_blocked(sql):
    with pytest.raises(UnsafeSQL):
        validate(sql)


def test_sandbox_has_only_allowed_tables(con):
    names = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    assert names == {"sales_clean", "health_index"}


def test_file_access_is_disabled_even_without_the_text_guard(con):
    with pytest.raises(Exception):
        con.execute("SELECT * FROM read_csv('data/raw/salesdaily.csv')").fetchall()


def test_real_database_survives_a_drop_inside_the_sandbox():
    sandbox = open_sandbox(DB)
    sandbox.execute("DROP TABLE sales_clean")   # raw SQL, guard bypassed on purpose
    real = duckdb.connect(str(DB), read_only=True)
    assert real.execute("SELECT COUNT(*) FROM sales_clean").fetchone()[0] == 2106
    real.close()