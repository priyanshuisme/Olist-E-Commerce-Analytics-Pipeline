"""The evaluation questions are data the whole eval depends on, so they get tests too."""
import json

import pytest

import config
from src.ai.sql_guard import check_sql

QUESTIONS = json.loads((config.EVAL_DIR / "questions.json").read_text())
TABLES = config.AI_SILVER_TABLES + config.AI_GOLD_TABLES


def test_there_are_20_questions_with_unique_ids_and_all_difficulty_levels():
    assert len(QUESTIONS) == 20
    assert len({q["id"] for q in QUESTIONS}) == 20
    assert {q["difficulty"] for q in QUESTIONS} == {"easy", "medium", "hard", "tricky"}


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: f"Q{q['id']}")
def test_every_reference_sql_passes_the_guard(q):
    r = check_sql(q["reference_sql"], TABLES)
    assert r.allowed, r.reason
    assert q["question"].strip() and q["notes"].strip()


def test_reference_sql_follows_the_business_rules():
    for q in QUESTIONS:
        sql = q["reference_sql"].lower()
        assert "order_payment" not in sql, f"Q{q['id']} sums the repeated payment columns"
        assert "customer_id" not in sql or "customer_unique_id" in sql


@pytest.mark.skipif(not (config.GOLD_DIR / "sales_monthly").exists(), reason="pipeline output not built")
def test_every_reference_sql_executes_on_the_real_tables(spark):
    from src.ai.factory import register_ai_views
    register_ai_views(spark)
    for q in QUESTIONS:
        rows = spark.sql(q["reference_sql"]).collect()
        assert rows, f"Q{q['id']} reference returned no rows"
