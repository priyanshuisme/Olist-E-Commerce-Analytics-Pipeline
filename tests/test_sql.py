"""Tests for sql/analysis.sql: every query runs and returns the expected columns,
known-value checks on small hand-built data, and integration checks on the real
silver/gold tables (skipped when the pipeline has not been run)."""
import re
from datetime import date, datetime
from decimal import Decimal as D

import pytest
from pyspark.sql import functions as F

import config
from src import io_utils, sql_runner

QUERIES = sql_runner.parse_queries(io_utils.read_text(config.ANALYSIS_SQL))

EXPECTED_COLUMNS = {
    "1": ["customer_state", "category", "revenue", "category_rank"],
    "2": ["order_month", "revenue", "prev_month", "prev_revenue", "mom_growth_pct"],
    "3": ["order_month", "revenue", "running_total", "moving_avg_3m"],
    "4": ["customer_unique_id", "delivered_orders", "avg_delay_days", "overall_avg_delay_days", "delay_vs_overall_days"],
    "5": ["late_rank", "seller_state", "deliveries", "late_deliveries", "late_rate_pct"],
    "6": ["customer_unique_id", "first_order_date", "number_of_orders", "days_to_second_order"],
    "7": ["revenue_rank", "category", "revenue", "revenue_pct", "cumulative_pct", "pareto_class"],
    "8a": ["customer_state", "delivered_orders", "delivered_revenue", "late_revenue", "late_revenue_pct"],
    "8b": ["customer_state", "delivered_orders", "delivered_revenue", "late_revenue", "late_revenue_pct"],
}

DETAILS_SCHEMA = (
    "order_id string, customer_unique_id string, customer_state string, seller_id string,"
    " product_category_name_english string, price decimal(10,2), order_status string,"
    " order_purchase_timestamp timestamp, delivery_delay_days int, is_late boolean"
)


def od(order, cust, state, seller, cat, price, status="delivered", ts=datetime(2018, 1, 1), delay=None):
    """One order_details row. is_late is NULL exactly when the delay is NULL."""
    late = None if delay is None else delay > 0
    return (order, cust, state, seller, cat, D(str(price)), status, ts, delay, late)


def register(spark, details=None, monthly=None, sellers=None):
    if details is not None:
        spark.createDataFrame(details, DETAILS_SCHEMA).createOrReplaceTempView("order_details")
    if monthly is not None:
        spark.createDataFrame([(m, D(str(r))) for m, r in monthly],
                              "order_month string, revenue decimal(21,2)").createOrReplaceTempView("sales_monthly")
    if sellers is not None:
        spark.createDataFrame(sellers, "seller_id string, seller_state string").createOrReplaceTempView("sellers")


def run(spark, qid):
    df = sql_runner.run_query(spark, QUERIES[qid])
    assert df.columns == EXPECTED_COLUMNS[qid]
    return df.collect()


# --- the query file itself -------------------------------------------------
def test_file_contains_the_expected_queries():
    assert list(QUERIES) == ["1", "2", "3", "4", "5", "6", "7", "8a", "8b"]


def test_every_query_is_documented():
    for q in QUERIES.values():
        comments = [l for l in q.sql.splitlines() if l.strip().startswith("--")]
        assert len(comments) >= 4, f"query {q.id} needs a comment block"
        assert "NULL handling" in q.sql, f"query {q.id} must state how NULLs are handled"


def test_no_query_touches_the_repeated_payment_columns():
    """order_payment_* repeats on every item row, so summing it would inflate money."""
    for q in QUERIES.values():
        code = "\n".join(l for l in q.sql.splitlines() if not l.strip().startswith("--")).lower()
        assert "order_payment" not in code and "payment_value" not in code, f"query {q.id}"


def test_select_queries_resolves_variants():
    assert [q.id for q in sql_runner.select_queries(QUERIES, "8")] == ["8a", "8b"]
    assert [q.id for q in sql_runner.select_queries(QUERIES, "3")] == ["3"]
    assert [q.id for q in sql_runner.select_queries(QUERIES, "8a")] == ["8a"]
    with pytest.raises(KeyError):
        sql_runner.select_queries(QUERIES, "99")


def test_plan_summary_counts_scans_and_columns():
    plan = ("(1) Scan parquet\nReadSchema: struct<a:string,price:decimal(10,2),is_late:boolean>\n"
            "(2) Scan parquet\nReadSchema: struct<x:int>\n+- Scan parquet  (1)\n")
    assert sql_runner.plan_summary(plan) == {"scans": 2, "columns_per_scan": [3, 1]}


# --- known-value checks on small data -------------------------------------
def test_q1_top3_categories_per_state(spark):
    register(spark, details=[
        od("o1", "u1", "SP", "s", "toys", 100), od("o2", "u2", "SP", "s", "books", 50),
        od("o3", "u3", "SP", "s", "tools", 30), od("o4", "u4", "SP", "s", "food", 10),
        od("o5", "u5", "SP", "s", "food", 999, status="canceled"),  # not revenue
        od("o6", "u6", "RJ", "s", "toys", 20),
    ])
    rows = run(spark, "1")
    got = [(r.customer_state, r.category, r.revenue, r.category_rank) for r in rows]
    assert got == [("RJ", "toys", D("20.00"), 1),
                   ("SP", "toys", D("100.00"), 1), ("SP", "books", D("50.00"), 2), ("SP", "tools", D("30.00"), 3)]


def test_q2_growth_is_null_for_first_month_and_after_a_gap(spark):
    register(spark, monthly=[("2018-01", 100), ("2018-02", 150), ("2018-03", 100), ("2018-05", 200), ("2018-06", 100)])
    growth = {r.order_month: r.mom_growth_pct for r in run(spark, "2")}
    assert growth["2018-01"] is None  # first month has no previous month
    assert growth["2018-02"] == D("50.00")
    assert growth["2018-03"] == D("-33.33")
    assert growth["2018-05"] is None  # 2018-04 is missing, previous row is not the previous month
    assert growth["2018-06"] == D("-50.00")


def test_q3_running_total_and_moving_average(spark):
    register(spark, monthly=[("2018-01", 100), ("2018-02", 150), ("2018-03", 100), ("2018-05", 200), ("2018-06", 100)])
    rows = run(spark, "3")
    assert [r.running_total for r in rows] == [D(x) for x in ("100.00", "250.00", "350.00", "550.00", "650.00")]
    assert [r.moving_avg_3m for r in rows] == [None, None, D("116.67"), D("150.00"), D("133.33")]
    assert rows[-1].running_total == D("650.00")  # equals the sum of all months


def test_q4_uses_order_level_delays_and_skips_unknown(spark):
    register(spark, details=[
        od("o1", "u1", "SP", "s", "c", 5, delay=10), od("o1", "u1", "SP", "s", "c", 5, delay=10),  # 2 items, 1 order
        od("o2", "u1", "SP", "s", "c", 5, delay=20),
        od("o3", "u2", "SP", "s", "c", 5, delay=-5),
        od("o4", "u3", "SP", "s", "c", 5, delay=0),
        od("o5", "u4", "SP", "s", "c", 5, delay=30),
        od("o6", "u5", "SP", "s", "c", 5, delay=None),  # delivered but no date -> unknown, ignored
        od("o7", "u6", "SP", "s", "c", 5, status="canceled", delay=99),  # not delivered -> ignored
    ])
    rows = run(spark, "4")
    # order-level overall average = (10 + 20 - 5 + 0 + 30) / 5 = 11
    assert [(r.customer_unique_id, r.delivered_orders, r.avg_delay_days, r.overall_avg_delay_days, r.delay_vs_overall_days)
            for r in rows] == [("u4", 1, 30.0, 11.0, 19.0), ("u1", 2, 15.0, 11.0, 4.0)]


def test_q5_seller_state_late_rates(spark):
    def deliveries(prefix, state_seller, n, n_late, null_delay=0):
        rows = [od(f"{prefix}{i}", f"c{prefix}{i}", "SP", state_seller, "c", 5, delay=5 if i < n_late else -3) for i in range(n)]
        rows += [od(f"{prefix}n{i}", f"c{prefix}n{i}", "SP", state_seller, "c", 5, delay=None) for i in range(null_delay)]
        return rows

    register(
        spark,
        details=deliveries("a", "s_sp", 120, 30, null_delay=10) + deliveries("b", "s_rj", 110, 11) + deliveries("c", "s_mg", 5, 5),
        sellers=[("s_sp", "SP"), ("s_rj", "RJ"), ("s_mg", "MG")],
    )
    rows = run(spark, "5")
    # MG has only 5 deliveries (below the 100 minimum). The 10 unknown-outcome SP rows are ignored.
    assert [(r.late_rank, r.seller_state, r.deliveries, r.late_deliveries, r.late_rate_pct) for r in rows] == [
        (1, "SP", 120, 30, D("25.00")), (2, "RJ", 110, 11, D("10.00"))]


def test_q6_repeat_purchase_analysis(spark):
    register(spark, details=[
        od("o1", "c1", "SP", "s", "x", 5, ts=datetime(2018, 1, 1, 10)), od("o1", "c1", "SP", "s", "x", 5, ts=datetime(2018, 1, 1, 10)),  # 2 items
        od("o2", "c1", "SP", "s", "x", 5, ts=datetime(2018, 1, 11, 10)),
        od("o3", "c1", "SP", "s", "x", 5, ts=datetime(2018, 3, 1, 10)),
        od("o4", "c2", "SP", "s", "x", 5, ts=datetime(2018, 5, 5)),
        od("o5", "c3", "SP", "s", "x", 5, status="canceled", ts=datetime(2017, 12, 1)),  # never a real purchase
        od("o6", "c3", "SP", "s", "x", 5, ts=datetime(2018, 2, 1)),
    ])
    got = [(r.customer_unique_id, r.first_order_date, r.number_of_orders, r.days_to_second_order) for r in run(spark, "6")]
    assert got == [("c1", date(2018, 1, 1), 3, 10),
                   ("c2", date(2018, 5, 5), 1, None),  # no second order -> NULL, not 0
                   ("c3", date(2018, 2, 1), 1, None)]  # the cancelled order is not the "first order"


def test_q7_pareto_classes_and_cumulative_percent(spark):
    register(spark, details=[
        od("o1", "u1", "SP", "s", "toys", 100), od("o2", "u2", "SP", "s", "books", 50),
        od("o3", "u3", "SP", "s", "tools", 30), od("o4", "u4", "SP", "s", "food", 10),
        od("o5", "u5", "RJ", "s", "toys", 20), od("o6", "u6", "SP", "s", "food", 999, status="canceled"),
    ])
    rows = run(spark, "7")
    assert [(r.category, r.revenue, r.revenue_pct, r.cumulative_pct, r.pareto_class) for r in rows] == [
        ("toys", D("120.00"), 57.14, 57.14, "A (top 80%)"),
        ("books", D("50.00"), 23.81, 80.95, "A (top 80%)"),  # still needed to reach 80%
        ("tools", D("30.00"), 14.29, 95.24, "B (last 20%)"),
        ("food", D("10.00"), 4.76, 100.0, "B (last 20%)")]


def _query8_fixture():
    return [
        od("o1", "u1", "SP", "s", "c", 70, delay=-1),
        od("o2", "u2", "SP", "s", "c", 30, delay=5),
        od("o3", "u3", "SP", "s", "c", 500, delay=None),  # delivered, unknown outcome -> excluded everywhere
        od("o4", "u4", "SP", "s", "c", 999, status="canceled", delay=3),
        od("o5", "u5", "RJ", "s", "c", 50, delay=-2),
        od("o6", "u6", "MG", "s", "c", 10, status="canceled"),  # state with no qualifying rows
    ]


def test_q8_both_versions_return_the_same_known_result(spark):
    register(spark, details=_query8_fixture())
    a, b = run(spark, "8a"), run(spark, "8b")
    expected = [("SP", 2, D("100.00"), D("30.00"), D("30.00")), ("RJ", 1, D("50.00"), D("0.00"), D("0.00"))]
    assert [tuple(r) for r in a] == expected
    assert [tuple(r) for r in b] == expected


def test_q8_optimized_version_scans_the_table_once(spark, tmp_path):
    # In-memory rows are planned as a LocalTableScan, so write real Parquet to count file scans.
    path = str(tmp_path / "order_details")
    spark.createDataFrame(_query8_fixture(), DETAILS_SCHEMA).write.parquet(path)
    spark.read.parquet(path).createOrReplaceTempView("order_details")
    scans = {qid: sql_runner.plan_summary(sql_runner.explain_text(sql_runner.run_query(spark, QUERIES[qid])))["scans"]
             for qid in ("8a", "8b")}
    assert scans["8b"] == 1 and scans["8a"] > scans["8b"]


# --- integration: real silver/gold tables ---------------------------------
REAL = (config.SILVER_DIR / "order_details").exists() and (config.GOLD_DIR / "sales_monthly").exists()
real = pytest.mark.skipif(not REAL, reason="run main.py first to create the silver and gold tables")


@pytest.fixture
def real_views(spark):
    sql_runner.load_views(spark)  # replaces any fixture views with the real tables
    return spark


def _delivered_revenue(spark):
    orders = spark.read.parquet(str(config.SILVER_DIR / "orders")).filter("order_status = 'delivered'").select("order_id")
    items = spark.read.parquet(str(config.SILVER_DIR / "order_items"))
    return items.join(orders, "order_id").agg(F.sum("price")).first()[0]


@real
@pytest.mark.parametrize("qid", list(EXPECTED_COLUMNS))
def test_real_every_query_runs_and_returns_rows(real_views, qid):
    df = sql_runner.run_query(real_views, QUERIES[qid])
    assert df.columns == EXPECTED_COLUMNS[qid]
    assert len(df.take(1)) == 1


@real
def test_real_q2_first_month_growth_is_null(real_views):
    rows = sql_runner.run_query(real_views, QUERIES["2"]).collect()
    assert rows[0].order_month == "2016-09" and rows[0].mom_growth_pct is None


@real
def test_real_q3_final_running_total_equals_total_delivered_revenue(real_views):
    last = sql_runner.run_query(real_views, QUERIES["3"]).collect()[-1]
    assert last.running_total == _delivered_revenue(real_views)


@real
def test_real_q7_revenue_sums_to_total_and_reaches_100_percent(real_views):
    df = sql_runner.run_query(real_views, QUERIES["7"])
    assert df.agg(F.sum("revenue")).first()[0] == _delivered_revenue(real_views)
    assert df.orderBy(F.desc("revenue_rank")).first().cumulative_pct == pytest.approx(100.0, abs=0.01)


@real
def test_real_q1_has_at_most_three_categories_per_state(real_views):
    df = sql_runner.run_query(real_views, QUERIES["1"])
    assert df.groupBy("customer_state").count().agg(F.max("count")).first()[0] <= 3
    assert df.select("customer_state").distinct().count() == real_views.table("order_details").select("customer_state").distinct().count()


@real
def test_real_q4_only_returns_customers_above_the_overall_average(real_views):
    df = sql_runner.run_query(real_views, QUERIES["4"])
    assert df.filter("avg_delay_days <= overall_avg_delay_days").count() == 0


@real
def test_real_q5_applies_the_minimum_volume_rule(real_views):
    df = sql_runner.run_query(real_views, QUERIES["5"])
    assert df.filter("deliveries < 100").count() == 0
    assert df.first().late_rank == 1


@real
def test_real_q8_versions_return_identical_rows(real_views):
    a = sql_runner.run_query(real_views, QUERIES["8a"]).collect()
    b = sql_runner.run_query(real_views, QUERIES["8b"]).collect()
    assert [tuple(r) for r in a] == [tuple(r) for r in b] and len(a) == 27
