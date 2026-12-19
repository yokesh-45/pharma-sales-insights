import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import ask_engine  # noqa: E402
from sql_guard import open_sandbox  # noqa: E402

DB = ROOT / "data" / "processed" / "sales.duckdb"

RULE_QUESTIONS = [
    "show zero sales days",
    "any unusual spikes?",
    "what is the health index",
    "weekend vs weekday sales",
    "winter seasonality by month",
    "yearly trend",
    "compare drug categories",
]


@pytest.fixture(scope="module")
def con():
    return open_sandbox(DB)


@pytest.mark.parametrize("question", RULE_QUESTIONS)
def test_rule_based_fallback_answers(con, question):
    ans = ask_engine.answer(question, con, use_llm=False)
    assert not ans.error
    assert ans.sql_source == "rules"
    assert ans.explanation_source == "rules"
    assert len(ans.df) > 0
    assert ans.explanation


def test_unknown_question_gives_a_helpful_error(con):
    ans = ask_engine.answer("tell me a joke", con, use_llm=False)
    assert ans.error


def test_guard_blocks_destructive_gemini_sql_and_rules_take_over(con, monkeypatch):
    monkeypatch.setattr(ask_engine, "_generate", lambda prompt, system: "DROP TABLE sales_clean")
    ans = ask_engine.answer("show the health index", con, use_llm=True)
    assert ans.sql_source == "rules"
    assert any("guard blocked" in n.lower() for n in ans.notes)
    assert con.execute("SELECT COUNT(*) FROM sales_clean").fetchone()[0] == 2106


def test_gemini_failure_falls_back_to_rules(con, monkeypatch):
    def boom(prompt, system):
        raise RuntimeError("429 quota exceeded")

    monkeypatch.setattr(ask_engine, "_generate", boom)
    ans = ask_engine.answer("yearly trend", con, use_llm=True)
    assert ans.sql_source == "rules"
    assert ans.explanation_source == "rules"
    assert any("unavailable" in n.lower() for n in ans.notes)


def test_broken_gemini_sql_is_repaired_once(con, monkeypatch):
    replies = iter(["SELECT missing_column FROM sales_clean",
                    "SELECT COUNT(*) AS n FROM sales_clean",
                    "The table has 2106 daily rows."])
    monkeypatch.setattr(ask_engine, "_generate", lambda prompt, system: next(replies))
    ans = ask_engine.answer("how many rows are there", con, use_llm=True)
    assert ans.sql_source == "gemini"
    assert int(ans.df["n"].iloc[0]) == 2106
    assert ans.explanation == "The table has 2106 daily rows."