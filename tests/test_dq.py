from datetime import date, datetime, timezone
from decimal import Decimal as D

from src import dq, io_utils

RUN = dq.RunInfo("test-run", datetime(2018, 11, 1, tzinfo=timezone.utc))


def status(rows, name=None):
    """Statuses of the rows (optionally only those whose check_name starts with `name`)."""
    return [r["status"] for r in rows if name is None or r["check_name"].startswith(name)]


def rules(**kw):
    base = dict(table_keys={}, expected_schemas={}, delivered_statuses=["delivered"],
                freshness_max_age_days=30, freshness_reference=date(2018, 10, 31), referential_rules=[])
    base.update(kw)
    return dq.DQRules(**base)


# --- row shape -------------------------------------------------------------
def test_result_rows_have_all_audit_columns(spark):
    df = spark.createDataFrame([("a",)], "k string")
    row = dq.check_nulls(RUN, "silver", "t", df, ["k"])[0]
    assert list(row) == dq.AUDIT_COLUMNS
    assert row["run_id"] == "test-run" and row["layer"] == "silver" and row["table"] == "t"
    assert row["status"] in (dq.PASS, dq.FAIL)


# --- nulls -----------------------------------------------------------------
def test_null_check_passes_on_clean_data(spark):
    df = spark.createDataFrame([("a", 1), ("b", 2)], "k string, v int")
    assert status(dq.check_nulls(RUN, "silver", "t", df, ["k", "v"])) == ["PASS", "PASS"]


def test_null_check_fails_when_key_is_null(spark):
    df = spark.createDataFrame([("a", 1), (None, 2)], "k string, v int")
    rows = dq.check_nulls(RUN, "silver", "t", df, ["k", "v"])
    assert status(rows, "null_check:k") == ["FAIL"] and rows[0]["actual"] == "1"
    assert status(rows, "null_check:v") == ["PASS"]


def test_null_check_fails_on_missing_column(spark):
    df = spark.createDataFrame([("a",)], "k string")
    assert status(dq.check_nulls(RUN, "bronze", "t", df, ["k", "gone"]), "null_check:gone") == ["FAIL"]


# --- duplicates ------------------------------------------------------------
def test_duplicate_check_passes_on_unique_keys(spark):
    df = spark.createDataFrame([("a", 1), ("a", 2)], "k string, n int")
    assert status(dq.check_duplicates(RUN, "silver", "t", df, ["k", "n"])) == ["PASS"]


def test_duplicate_check_fails_on_injected_duplicate_key(spark):
    df = spark.createDataFrame([("a", 1), ("b", 2), ("a", 3)], "k string, v int")
    row = dq.check_duplicates(RUN, "bronze", "t", df, ["k"])[0]
    assert row["status"] == "FAIL" and row["actual"] == "1"


def test_duplicate_check_fails_gracefully_when_key_column_missing(spark):
    df = spark.createDataFrame([("a",)], "k string")
    row = dq.check_duplicates(RUN, "bronze", "t", df, ["nope"])[0]
    assert row["status"] == "FAIL" and "missing" in row["details"]


# --- schema ----------------------------------------------------------------
EXPECTED = {"k": "string", "n": "int"}


def test_schema_check_passes_ignoring_column_order(spark):
    df = spark.createDataFrame([(1, "a")], "n int, k string")
    assert status(dq.check_schema(RUN, "silver", "t", df, EXPECTED)) == ["PASS"]


def test_schema_check_fails_on_missing_column(spark):
    df = spark.createDataFrame([("a",)], "k string")
    row = dq.check_schema(RUN, "bronze", "t", df, EXPECTED)[0]
    assert row["status"] == "FAIL" and "missing columns ['n']" in row["details"]


def test_schema_check_fails_on_wrong_type_and_extra_column(spark):
    df = spark.createDataFrame([("a", "1", 9)], "k string, n string, extra int")
    row = dq.check_schema(RUN, "silver", "t", df, EXPECTED)[0]
    assert row["status"] == "FAIL"
    assert "unexpected columns ['extra']" in row["details"] and "n: expected int, got string" in row["details"]


# --- counts ----------------------------------------------------------------
def test_count_match(spark):
    assert status(dq.check_count_match(RUN, "bronze", "t", "c", 5, 5)) == ["PASS"]
    assert status(dq.check_count_match(RUN, "bronze", "t", "c", 5, 4)) == ["FAIL"]


def test_bronze_silver_recon_explains_dedup_and_null_key_removal(spark):
    # bronze: 1 duplicate of "a", 1 NULL key, 2 good keys -> silver should hold 2 rows
    bronze = spark.createDataFrame([("a", 1), ("a", 1), (None, 2), ("b", 3)], "k string, v int")
    good = spark.createDataFrame([("a", 1), ("b", 3)], "k string, v int")
    row = dq.check_bronze_silver_recon(RUN, "t", bronze, good, ["k"], ["k"])[0]
    assert row["status"] == "PASS" and row["expected"] == "2"
    assert "null-key rows=1" in row["details"] and "duplicate rows=1" in row["details"]

    # silver that kept the duplicate -> FAIL
    bad = spark.createDataFrame([("a", 1), ("a", 1), ("b", 3)], "k string, v int")
    assert dq.check_bronze_silver_recon(RUN, "t", bronze, bad, ["k"], ["k"])[0]["status"] == "FAIL"


def test_bronze_silver_recon_uses_custom_note(spark):
    df = spark.createDataFrame([("z", 1), ("z", 2)], "k string, v int")
    collapsed = spark.createDataFrame([("z", 1)], "k string, v int")
    row = dq.check_bronze_silver_recon(RUN, "geo", df, collapsed, ["k"], ["k"], "collapsed per zip")[0]
    assert row["status"] == "PASS" and row["details"].startswith("collapsed per zip")


def test_order_details_recon_fails_when_rows_lost(spark):
    items = spark.createDataFrame([("o1", 1), ("o2", 1)], "order_id string, order_item_id int")
    orders = spark.createDataFrame([("o1", "c1"), ("o2", "c1")], "order_id string, customer_id string")
    customers = spark.createDataFrame([("c1",)], "customer_id string")
    ok = spark.createDataFrame([("o1", 1), ("o2", 1)], "order_id string, order_item_id int")
    lost = spark.createDataFrame([("o1", 1)], "order_id string, order_item_id int")
    assert status(dq.check_order_details_recon(RUN, items, orders, customers, ok)) == ["PASS"]
    assert status(dq.check_order_details_recon(RUN, items, orders, customers, lost)) == ["FAIL"]


# --- freshness -------------------------------------------------------------
def test_freshness_pass_and_fail(spark):
    df = spark.createDataFrame([(datetime(2018, 10, 17, 12, 0),)], "ts timestamp")
    ref = date(2018, 10, 31)  # latest is 14 days old
    assert status(dq.check_freshness(RUN, "silver", "orders", df, "ts", 30, ref)) == ["PASS"]
    row = dq.check_freshness(RUN, "silver", "orders", df, "ts", 7, ref)[0]
    assert row["status"] == "FAIL" and row["actual"] == "14 days old"


# --- financial reconciliation ---------------------------------------------
def _revenue_inputs(spark, gold_revenue):
    orders = spark.createDataFrame(
        [("o1", "delivered"), ("o2", "delivered"), ("o3", "canceled")], "order_id string, order_status string")
    items = spark.createDataFrame(
        [("o1", D("10.00")), ("o2", D("5.50")), ("o3", D("99.00"))], "order_id string, price decimal(10,2)")
    gold = spark.createDataFrame([(D(gold_revenue),)], "revenue decimal(21,2)")
    return orders, items, gold


def test_revenue_reconciliation_passes_when_totals_match(spark):
    orders, items, gold = _revenue_inputs(spark, "15.50")  # 10.00 + 5.50, cancelled excluded
    rows = dq.check_revenue_reconciliation(RUN, orders, items, gold, gold, ["delivered"])
    assert status(rows) == ["PASS", "PASS"]


def test_revenue_reconciliation_fails_on_mismatched_totals(spark):
    orders, items, gold = _revenue_inputs(spark, "15.49")  # one cent off
    rows = dq.check_revenue_reconciliation(RUN, orders, items, gold, gold, ["delivered"])
    assert status(rows) == ["FAIL", "FAIL"]
    assert rows[0]["expected"] == "15.50" and rows[0]["actual"] == "15.49"


# --- referential integrity -------------------------------------------------
def test_referential_integrity_catches_orphans(spark):
    parent = spark.createDataFrame([("o1",), ("o2",)], "order_id string")
    ok = spark.createDataFrame([("o1",), ("o2",), (None,)], "order_id string")  # NULL is not an orphan
    bad = spark.createDataFrame([("o1",), ("o9",)], "order_id string")
    assert status(dq.check_referential(RUN, "silver", "items", ok, "order_id", "orders", parent, "order_id")) == ["PASS"]
    row = dq.check_referential(RUN, "silver", "items", bad, "order_id", "orders", parent, "order_id")[0]
    assert row["status"] == "FAIL" and row["actual"] == "1"


# --- layer-level entry points ---------------------------------------------
def test_bronze_checks_catch_duplicate_missing_column_and_count_drift(spark):
    # orders: duplicate order_id, customer_id column dropped
    bronze = {"orders": spark.createDataFrame([("o1",), ("o1",), ("o2",)], "order_id string")}
    r = rules(
        table_keys={"bronze": {"orders": {"pk": ["order_id"], "required": ["customer_id"]}}},
        expected_schemas={"bronze": {"orders": {"order_id": "string", "customer_id": "string"}}},
    )
    rows = dq.bronze_checks(RUN, bronze, {"orders": 2}, r)  # CSV had 2 rows, bronze has 3
    assert status(rows, "count_csv_vs_bronze") == ["FAIL"]
    assert status(rows, "duplicate_check") == ["FAIL"]
    assert status(rows, "null_check:customer_id") == ["FAIL"]  # missing column
    assert status(rows, "schema_check") == ["FAIL"]


def test_missing_table_is_reported_as_fail(spark):
    r = rules(expected_schemas={"silver": {"orders": {"order_id": "string"}}})
    rows = dq.silver_checks(RUN, {}, {}, r)
    assert [(x["check_name"], x["status"]) for x in rows] == [("table_exists", "FAIL")]


def test_gold_checks_catch_silver_gold_count_mismatch(spark):
    silver = {
        "orders": spark.createDataFrame([("o1", "delivered")], "order_id string, order_status string"),
        "order_items": spark.createDataFrame([("o1", D("10.00"))], "order_id string, price decimal(10,2)"),
        "order_details": spark.createDataFrame([("o1", "delivered")], "order_id string, order_status string"),
        "order_payments": spark.createDataFrame([("o1", D("10.00"))], "order_id string, payment_value decimal(10,2)"),
    }
    gold_ok = spark.createDataFrame([(1, 1, D("10.00"))], "orders bigint, items_sold bigint, revenue decimal(21,2)")
    gold_bad = spark.createDataFrame([(1, 5, D("10.00"))], "orders bigint, items_sold bigint, revenue decimal(21,2)")
    assert set(status(dq.gold_checks(RUN, silver, {"sales_daily": gold_ok, "sales_monthly": gold_ok}, rules()))) == {"PASS"}
    bad = dq.gold_checks(RUN, silver, {"sales_daily": gold_ok, "sales_monthly": gold_bad}, rules())
    failed = [(r["table"], r["check_name"]) for r in bad if r["status"] == "FAIL"]
    assert failed == [("sales_monthly", "silver_vs_gold_items_sold")]


# --- audit table + summary -------------------------------------------------
def test_audit_table_appends_and_accumulates_history(spark, tmp_path):
    df = spark.createDataFrame([("a",)], "k string")
    rows = dq.check_nulls(RUN, "silver", "t", df, ["k"])
    path = tmp_path / "dq_results"
    for _ in range(2):  # two runs
        io_utils.append_parquet(dq.results_to_df(spark, rows), path, "audit")
    out = spark.read.parquet(str(path))
    assert out.count() == 2 and out.columns == dq.AUDIT_COLUMNS
    assert dict(out.dtypes)["run_timestamp"] == "timestamp"


def test_summarize_counts_and_lists_failures(spark):
    df = spark.createDataFrame([("a",), (None,)], "k string")
    rows = dq.check_nulls(RUN, "silver", "t", df, ["k"]) + dq.check_duplicates(RUN, "bronze", "t", df, ["k"])
    lines, n_fail = dq.summarize(rows)
    assert n_fail == 1
    assert any(l.startswith("TOTAL") and l.endswith("FAIL") for l in lines)
    assert any(l.startswith("DQ FAIL [silver.t] null_check:k") for l in lines)
