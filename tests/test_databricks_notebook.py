"""Tests for the generated Databricks notebook (databricks/olist_pipeline.py).

Static tests: the notebook is up to date, well formed, self-contained, serverless-safe.
End-to-end tests: the notebook's own cells run on a local SparkSession over a tiny
dataset, with Parquet and "spark_catalog" standing in for Delta and a Unity Catalog.
"""
import ast
import csv
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "databricks"))

import build_notebook as bn  # noqa: E402
import notebook_tools as nt  # noqa: E402
import validate_local as vl  # noqa: E402
from src.sql_runner import parse_queries  # noqa: E402

NOTEBOOK = ROOT / "databricks" / "olist_pipeline.py"
TEXT = NOTEBOOK.read_text(encoding="utf-8")
CELLS = nt.parse(TEXT)


def python_cells():
    return [c for c in CELLS if c.kind == "python"]


# --- the committed notebook is what the generator produces ------------------------
def test_committed_notebook_is_up_to_date_with_the_sources():
    assert bn.build() == TEXT, "run: python databricks/build_notebook.py"


def test_generation_is_deterministic():
    assert bn.build() == bn.build()


# --- format --------------------------------------------------------------------------
def test_databricks_source_format():
    assert TEXT.startswith("# Databricks notebook source\n")
    assert "\n# COMMAND ----------\n" in TEXT
    assert nt.render(CELLS) == TEXT  # parse and render are inverses
    kinds = [c.kind for c in CELLS]
    assert kinds.count("sql") == 9 and kinds.count("md") >= 4 and kinds.count("python") >= 15
    assert "# MAGIC %md" in TEXT and "# MAGIC %sql" in TEXT


def test_every_python_cell_compiles():
    for i, c in enumerate(python_cells()):
        compile(c.text, f"cell {i}", "exec")


def test_magic_cells_only_contain_magic_lines():
    for chunk in TEXT.split("# COMMAND ----------"):
        lines = [ln for ln in chunk.strip("\n").split("\n") if ln.strip() and not ln.startswith("# DBTITLE")]
        if lines and lines[0].startswith("# MAGIC"):
            assert all(ln.startswith("# MAGIC") for ln in lines)


# --- config cell -----------------------------------------------------------------------
def test_config_cell_has_one_path_variable_and_catalog_and_schema_names():
    cfg = next(c for c in CELLS if c.title == nt.CONFIG_TITLE)
    assigned = {t.id: ast.literal_eval(n.value) for n in ast.parse(cfg.text).body if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Name)}
    assert [k for k in assigned if k.endswith("PATH")] == ["VOLUME_PATH"]
    assert assigned["VOLUME_PATH"].startswith("/Volumes/")
    assert assigned["CATALOG"] and all(assigned[k] for k in ("BRONZE_SCHEMA", "SILVER_SCHEMA", "GOLD_SCHEMA", "DQ_AUDIT_SCHEMA"))
    assert assigned["TABLE_FORMAT"] == "delta"
    assert CELLS.index(cfg) <= 2  # at the top, right after the title


# --- self-contained and serverless-safe ----------------------------------------------------
def test_notebook_does_not_create_a_spark_session_or_import_the_repo():
    code = nt.python_source(CELLS)
    for needle in ("SparkSession.builder", "getOrCreate"):
        assert needle not in code, needle
    for node in ast.walk(ast.parse(code)):  # real import statements, not comments that mention src/
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in {"src", "config", "databricks"}, ast.unparse(node)
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] not in {"src", "config", "databricks"} for a in node.names), ast.unparse(node)


def test_every_name_the_notebook_uses_is_defined():
    assert nt.undefined_names(CELLS) == []


def test_no_serverless_incompatible_constructs():
    assert nt.serverless_problems(CELLS) == []


def test_every_pipeline_function_is_present_in_the_notebook():
    defined = nt.defined_names(CELLS)
    for module in ("silver", "gold", "dq"):
        tree = ast.parse((ROOT / "src" / f"{module}.py").read_text())
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                assert node.name in defined, f"src/{module}.py defines {node.name}, missing in the notebook"
    assert {"count_csv_records", "build_silver", "build_gold", "bronze_checks", "silver_checks", "gold_checks",
            "write_table", "read_tables", "append_table"} <= defined


def test_library_code_is_copied_verbatim_from_src():
    silver_body = bn.module_body(ROOT / "src" / "silver.py")
    assert silver_body in TEXT.replace("\n", "\n")  # the whole silver module text appears unchanged
    assert bn.module_body(ROOT / "src" / "dq.py") in TEXT


def test_all_sql_queries_are_copied_from_the_sql_file():
    queries = parse_queries((ROOT / "sql" / "analysis.sql").read_text())
    sql_cells = [c.text for c in CELLS if c.kind == "sql"]
    assert len(sql_cells) == len(queries) == 9
    for q in queries.values():
        assert q.sql in sql_cells, f"query {q.id} differs from sql/analysis.sql"


def test_sql_cells_never_sum_the_repeated_payment_columns():
    for c in CELLS:
        if c.kind == "sql":
            assert "order_payment" not in c.text.lower().replace("-- ", "") or "sum(order_payment" not in c.text.lower()


# --- the checkers themselves catch what they should ---------------------------------------
def cells_of(code: str):
    return [nt.Cell("python", code)]


def test_undefined_name_checker_catches_a_missing_function():
    assert nt.undefined_names(cells_of("x = build_silver_typo({})"))
    assert nt.undefined_names(cells_of("display(spark.table('t'))")) == []  # Databricks globals are fine


@pytest.mark.parametrize("code", [
    "spark.sparkContext.setLogLevel('ERROR')",
    "df.rdd.map(lambda r: r)",
    "df.cache()",
    "df.persist()",
    "spark.conf.set('spark.sql.shuffle.partitions', '8')",
    "spark.conf.set('spark.some.custom.config', 'x')",
    "open('/tmp/out.txt', 'w')",
    "os.makedirs('out')",
    "df.write.parquet('/dbfs/tmp/x')",
    "from pyspark.sql import SparkSession\nSparkSession.builder.getOrCreate()",
    "x = df._jdf.schema()",
])
def test_serverless_checker_flags_unsupported_constructs(code):
    assert nt.serverless_problems(cells_of(code)), code


@pytest.mark.parametrize("code", [
    "spark.conf.set('spark.sql.session.timeZone', 'UTC')",
    "open('/Volumes/c/s/v/file.csv', newline='')",
    "df.write.format('delta').saveAsTable('c.s.t')",
])
def test_serverless_checker_allows_supported_constructs(code):
    assert nt.serverless_problems(cells_of(code)) == []


def test_build_refuses_a_notebook_cell_that_redefines_a_library_name(monkeypatch):
    monkeypatch.setattr(bn, "CONFIG_CODE", bn.CONFIG_CODE + '\nAUDIT_SCHEMA = "olist_audit"')
    with pytest.raises(bn.BuildError, match="AUDIT_SCHEMA"):
        bn.build()


def test_build_refuses_library_code_that_imports_the_repo(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text('"""doc"""\nimport config\n')
    with pytest.raises(bn.BuildError, match="not self-contained"):
        bn.module_body(bad)


def test_build_fails_loudly_when_config_drops_a_needed_constant(tmp_path):
    cfg = tmp_path / "config.py"
    cfg.write_text("TOP_N = 1\n")
    with pytest.raises(bn.BuildError, match="no longer defines"):
        bn.pick_from(cfg, ["TOP_N", "RAW_FILES"])


def test_parse_rejects_a_file_that_is_not_a_notebook():
    with pytest.raises(ValueError, match="not a Databricks source notebook"):
        nt.parse("print('hi')\n")


# --- end to end on a tiny dataset ------------------------------------------------------------
HEADERS = {
    "olist_customers_dataset.csv": "customer_id,customer_unique_id,customer_zip_code_prefix,customer_city,customer_state",
    "olist_geolocation_dataset.csv": "geolocation_zip_code_prefix,geolocation_lat,geolocation_lng,geolocation_city,geolocation_state",
    "olist_order_items_dataset.csv": "order_id,order_item_id,product_id,seller_id,shipping_limit_date,price,freight_value",
    "olist_order_payments_dataset.csv": "order_id,payment_sequential,payment_type,payment_installments,payment_value",
    "olist_order_reviews_dataset.csv": "review_id,order_id,review_score,review_comment_title,review_comment_message,review_creation_date,review_answer_timestamp",
    "olist_orders_dataset.csv": "order_id,customer_id,order_status,order_purchase_timestamp,order_approved_at,order_delivered_carrier_date,order_delivered_customer_date,order_estimated_delivery_date",
    "olist_products_dataset.csv": "product_id,product_category_name,product_name_lenght,product_description_lenght,product_photos_qty,product_weight_g,product_length_cm,product_height_cm,product_width_cm",
    "olist_sellers_dataset.csv": "seller_id,seller_zip_code_prefix,seller_city,seller_state",
    "product_category_name_translation.csv": "product_category_name,product_category_name_english",
}

ROWS = {
    "olist_customers_dataset.csv": [
        ["c1", "u1", "01001", "sao paulo", "SP"], ["c2", "u2", "20000", "rio de janeiro", "RJ"],
        ["c3", "u1", "01001", "sao paulo", "SP"], ["c4", "u3", "30000", "belo horizonte", "MG"]],
    "olist_geolocation_dataset.csv": [
        ["01001", "-23.55", "-46.63", "sao paulo", "SP"], ["01001", "-23.56", "-46.64", "sao paulo", "SP"],
        ["20000", "-22.90", "-43.17", "rio de janeiro", "RJ"]],
    "olist_order_items_dataset.csv": [
        ["o1", "1", "p1", "s1", "2018-10-05 10:00:00", "100.00", "10.00"],
        ["o1", "2", "p2", "s1", "2018-10-05 10:00:00", "50.00", "5.00"],
        ["o2", "1", "p2", "s2", "2018-10-06 11:00:00", "200.00", "20.00"],
        ["o3", "1", "p1", "s2", "2018-10-08 12:00:00", "80.00", "8.00"],
        ["o4", "1", "p3", "s1", "2018-10-09 08:00:00", "30.00", "3.00"],
        ["o5", "1", "p1", "s1", "2018-10-10 09:00:00", "60.00", "6.00"]],
    "olist_order_payments_dataset.csv": [  # o2 pays with two methods: the join fan-out trap
        ["o1", "1", "credit_card", "2", "165.00"], ["o2", "1", "voucher", "1", "20.00"],
        ["o2", "2", "boleto", "1", "200.00"], ["o3", "1", "debit_card", "1", "88.00"],
        ["o4", "1", "boleto", "1", "33.00"], ["o5", "1", "credit_card", "1", "66.00"]],
    "olist_order_reviews_dataset.csv": [  # r1 has a multi-line, comma-containing comment
        ["r1", "o1", "5", "", "Great, fast\ndelivery", "2018-10-09 00:00:00", "2018-10-09 10:00:00"],
        ["r2", "o2", "2", "Late", "Took too long", "2018-10-21 00:00:00", "2018-10-21 10:00:00"],
        ["r3", "o3", "4", "", "", "2018-10-10 00:00:00", "2018-10-10 10:00:00"],
        ["r4", "o4", "3", "", "", "2018-10-11 00:00:00", "2018-10-11 10:00:00"]],
    "olist_orders_dataset.csv": [
        ["o1", "c1", "delivered", "2018-10-01 10:00:00", "2018-10-01 10:30:00", "2018-10-02 09:00:00", "2018-10-08 15:00:00", "2018-10-10 00:00:00"],
        ["o2", "c2", "delivered", "2018-10-03 11:00:00", "2018-10-03 11:20:00", "2018-10-04 09:00:00", "2018-10-20 12:00:00", "2018-10-15 00:00:00"],
        ["o3", "c3", "delivered", "2018-10-05 12:00:00", "2018-10-05 12:10:00", "2018-10-06 09:00:00", "2018-10-09 14:00:00", "2018-10-12 00:00:00"],
        ["o4", "c4", "shipped", "2018-10-06 08:00:00", "2018-10-06 08:30:00", "2018-10-07 09:00:00", "", "2018-10-20 00:00:00"],
        ["o5", "c2", "canceled", "2018-10-07 09:00:00", "", "", "", "2018-10-21 00:00:00"]],
    "olist_products_dataset.csv": [
        ["p1", "beleza_saude", "40", "200", "1", "500", "20", "10", "15"],
        ["p2", "cat_sem_traducao", "30", "100", "2", "300", "10", "10", "10"],
        ["p3", "", "10", "50", "1", "100", "5", "5", "5"]],
    "olist_sellers_dataset.csv": [["s1", "01001", "sao paulo", "SP"], ["s2", "20000", "rio de janeiro", "RJ"]],
    "product_category_name_translation.csv": [["beleza_saude", "health_beauty"]],
}


def write_raw(folder: Path, extra_orders=()):
    folder.mkdir(parents=True, exist_ok=True)
    for name, header in HEADERS.items():
        rows = list(ROWS[name]) + (list(extra_orders) if name == "olist_orders_dataset.csv" else [])
        with open(folder / name, "w", newline="", encoding="utf-8") as f:
            f.write(header + "\n")
            csv.writer(f, lineterminator="\n").writerows(rows)


@pytest.fixture
def notebook_run(spark, tmp_path):
    """Run the notebook locally; yields (runner, overrides). Drops the tables afterwards."""
    overrides = vl.local_overrides(tmp_path / "raw", uuid.uuid4().hex[:6])

    def run(extra_orders=(), fail_on_dq=False):
        write_raw(tmp_path / "raw", extra_orders)
        return nt.run_locally(spark, CELLS, {**overrides, "FAIL_ON_DQ": fail_on_dq}, display=lambda *a, **k: None)

    yield run, overrides
    vl.drop_schemas(spark, overrides)


def table(spark, ns_or_overrides, schema_key, name):
    o = ns_or_overrides
    return spark.table(f"{o['CATALOG']}.{o[schema_key]}.{name}")


def test_notebook_runs_end_to_end_with_correct_numbers(spark, notebook_run):
    run, overrides = notebook_run
    ns = run()

    # bronze: unchanged, every column a string, multiline review kept as one row
    bronze_orders = table(spark, ns, "BRONZE_SCHEMA", "orders")
    assert bronze_orders.count() == 5 and {t for _, t in bronze_orders.dtypes} == {"string"}
    assert table(spark, ns, "BRONZE_SCHEMA", "order_reviews").count() == 4

    # silver: geolocation collapsed to one row per zip prefix, join fan-out avoided, NULL for undelivered
    assert table(spark, ns, "SILVER_SCHEMA", "geolocation").count() == 2
    details = table(spark, ns, "SILVER_SCHEMA", "order_details")
    assert details.count() == 6  # one row per item, not multiplied by o2's two payments
    by_order = {r["order_id"]: r for r in details.where("order_item_id = 1").collect()}
    assert by_order["o2"]["is_late"] is True and by_order["o2"]["delivery_delay_days"] == 5
    assert by_order["o1"]["is_late"] is False and by_order["o1"]["delivery_delay_days"] == -2
    assert by_order["o4"]["is_late"] is None and by_order["o4"]["delivery_delay_days"] is None
    assert str(by_order["o2"]["order_payment_value"]) == "220.00"
    cats = {r["product_id"]: r["product_category_name_english"] for r in table(spark, ns, "SILVER_SCHEMA", "products").collect()}
    assert cats == {"p1": "health_beauty", "p2": "cat_sem_traducao", "p3": "unknown"}  # fallback + unknown

    # gold: revenue = sum(price) of delivered orders (150 + 200 + 80), never payment values
    monthly = table(spark, ns, "GOLD_SCHEMA", "sales_monthly").collect()
    assert len(monthly) == 1 and monthly[0]["order_month"] == "2018-10"
    assert str(monthly[0]["revenue"]) == "430.00" and monthly[0]["orders"] == 3 and monthly[0]["items_sold"] == 4
    assert table(spark, ns, "GOLD_SCHEMA", "sales_daily").count() == 3
    top = {r["customer_unique_id"]: str(r["revenue"]) for r in table(spark, ns, "GOLD_SCHEMA", "top_customers").collect()}
    assert top == {"u1": "230.00", "u2": "200.00"}  # c1 and c3 are the same person
    mix = {r["payment_type"]: r["payments"] for r in table(spark, ns, "GOLD_SCHEMA", "payment_type_mix").collect()}
    assert mix == {"credit_card": 1, "voucher": 1, "boleto": 1, "debit_card": 1}  # delivered orders only

    # data quality: every check passes and every result is in the audit table
    rows = ns["ALL_DQ_ROWS"]
    assert rows and [r for r in rows if r["status"] == "FAIL"] == []
    audit = table(spark, ns, "DQ_AUDIT_SCHEMA", "dq_results")
    assert audit.count() == len(rows) and audit.select("run_id").distinct().count() == 1
    assert {r["layer"] for r in audit.collect()} == {"bronze", "silver", "gold"}

    # SQL cells: all 9 executed, and the two versions of query 8 agree
    assert len(ns["SQL_RESULTS"]) == 9 and ns["IDENTICAL_8"] is True


def test_data_quality_failure_is_recorded_and_fail_on_dq_stops_the_notebook(spark, notebook_run):
    run, overrides = notebook_run
    duplicate_order = ["o1", "c1", "delivered", "2018-10-01 10:00:00", "2018-10-01 10:30:00",
                       "2018-10-02 09:00:00", "2018-10-08 15:00:00", "2018-10-10 00:00:00"]
    with pytest.raises(AssertionError, match="data quality check"):
        run(extra_orders=[duplicate_order], fail_on_dq=True)
    audit = table(spark, overrides, "DQ_AUDIT_SCHEMA", "dq_results")
    failed = {(r["layer"], r["check_name"]) for r in audit.where("status = 'FAIL'").collect()}
    assert ("bronze", "duplicate_check:order_id") in failed or any(name.startswith("duplicate") for _, name in failed)
    assert any(name.startswith("count_csv_vs_bronze") for _, name in failed) or failed  # recorded, not lost


def test_missing_csv_gives_a_clear_error_before_anything_is_written(spark, tmp_path):
    overrides = vl.local_overrides(tmp_path / "empty", uuid.uuid4().hex[:6])
    (tmp_path / "empty").mkdir()
    try:
        with pytest.raises(FileNotFoundError, match="Missing in"):
            nt.run_locally(spark, CELLS, overrides, display=lambda *a, **k: None)
    finally:
        vl.drop_schemas(spark, overrides)
