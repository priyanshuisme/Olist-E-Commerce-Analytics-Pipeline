import pytest

from src import io_utils, sql_runner
import config
from src.ai.sql_guard import check_sql

TABLES = ["order_details", "sales_monthly", "payment_type_mix"]


def ok(sql, **kw):
    r = check_sql(sql, TABLES, **kw)
    assert r.allowed, f"expected ALLOW, got: {r.reason}"
    return r


def rejected(sql, fragment=None):
    r = check_sql(sql, TABLES)
    assert not r.allowed, f"expected REJECT for: {sql!r}"
    assert r.sql == ""
    if fragment:
        assert fragment.lower() in r.reason.lower(), r.reason
    return r


# --- accepted queries ------------------------------------------------------
@pytest.mark.parametrize("sql", [
    "SELECT SUM(price) FROM order_details WHERE order_status = 'delivered'",
    "select count(*) from ORDER_DETAILS",  # case-insensitive names
    "WITH x AS (SELECT order_id FROM order_details) SELECT COUNT(DISTINCT order_id) FROM x",
    "SELECT a.order_month FROM sales_monthly a JOIN payment_type_mix b ON 1 = 1",
    "SELECT order_month, LAG(revenue) OVER (ORDER BY order_month) FROM sales_monthly",
    "SELECT 1 AS one UNION ALL SELECT 2",
    "SELECT * FROM (SELECT order_id FROM order_details) t",
    "SELECT order_id FROM order_details WHERE order_status = 'delete'",  # keyword inside a literal
    "SELECT order_id FROM order_details WHERE order_status = 'a;b'",  # semicolon inside a literal
    "SELECT order_id FROM order_details WHERE order_status = 'it''s'",  # escaped quote
    "SELECT `order_id` FROM order_details",
    "SELECT date_add(order_purchase_timestamp, 1) FROM order_details",  # 'add'-like names are fine
    "SELECT order_id FROM order_details;",  # one trailing semicolon
    "SELECT order_id /* harmless note */ FROM order_details -- trailing note",
])
def test_valid_queries_are_accepted(sql):
    ok(sql)


def test_cte_names_are_allowed_but_real_unknown_tables_are_not():
    ok("WITH secret AS (SELECT 1 AS a) SELECT a FROM secret")
    rejected("WITH x AS (SELECT 1 AS a) SELECT * FROM secret", "unknown table")


# --- rejected: dangerous statements ---------------------------------------
@pytest.mark.parametrize("sql,fragment", [
    ("INSERT INTO order_details VALUES (1)", "SELECT"),
    ("UPDATE order_details SET price = 0", "SELECT"),
    ("DELETE FROM order_details", "SELECT"),
    ("DROP TABLE order_details", "SELECT"),
    ("ALTER TABLE order_details ADD COLUMNS (x INT)", "SELECT"),
    ("CREATE TABLE t AS SELECT * FROM order_details", "SELECT"),
    ("CREATE OR REPLACE TEMP VIEW v AS SELECT 1", "SELECT"),
    ("TRUNCATE TABLE order_details", "SELECT"),
    ("MERGE INTO order_details t USING sales_monthly s ON 1=1 WHEN MATCHED THEN DELETE", "SELECT"),
    ("SHOW TABLES", "SELECT"),
    ("DESCRIBE order_details", "SELECT"),
    ("EXPLAIN SELECT 1", "SELECT"),
    ("SET spark.sql.shuffle.partitions=1", "SELECT"),
    ("USE default", "SELECT"),
    ("GRANT ALL ON order_details TO x", "SELECT"),
    ("dRoP tAbLe order_details", "SELECT"),  # mixed case
])
def test_non_select_statements_are_rejected(sql, fragment):
    rejected(sql, fragment)


@pytest.mark.parametrize("sql,keyword", [
    ("WITH x AS (SELECT 1) INSERT INTO order_details SELECT * FROM x", "INSERT"),
    ("SELECT * FROM order_details WHERE order_id IN (DELETE FROM order_details)", "DELETE"),
    ("SELECT 1 UNION SELECT 2 EXCEPT DROP", "DROP"),
    ("SELECT order_id FROM order_details WHERE 1=1 AND UPDATE", "UPDATE"),
])
def test_forbidden_keywords_anywhere_are_rejected(sql, keyword):
    rejected(sql, keyword)


# --- rejected: multiple statements and hidden statements ------------------
@pytest.mark.parametrize("sql", [
    "SELECT 1; SELECT 2",
    "SELECT 1; DROP TABLE order_details",
    "SELECT order_id FROM order_details; DELETE FROM order_details;",
    "SELECT 1;; SELECT 2",
    "SELECT order_id FROM order_details;\nINSERT INTO sales_monthly VALUES (1)",
])
def test_multiple_statements_are_rejected(sql):
    rejected(sql)


@pytest.mark.parametrize("sql", [
    "SELECT 1 /* ; DROP TABLE order_details */",
    "SELECT 1 -- ; DELETE FROM order_details",
    "SELECT 1 /* DROP TABLE order_details */",
    "SELECT 1 -- DROP TABLE order_details",
    "SELECT 1 /* x */ ; /* y */ DROP TABLE order_details",
])
def test_comments_hiding_statements_are_rejected(sql):
    rejected(sql)


def test_ordinary_words_in_comments_are_not_mistaken_for_statements():
    r = ok("SELECT order_id FROM order_details -- we drop nothing here, just set the scene and delete no rows")
    assert "drop" not in r.sql.lower()  # the comment was stripped, not executed


def test_unterminated_comment_or_quote_is_rejected():
    rejected("SELECT 1 /* never closed", "unterminated")
    rejected("SELECT 'never closed FROM order_details", "unterminated")


def test_comments_are_stripped_from_the_sql_that_is_executed():
    r = ok("SELECT order_id /* note */ FROM order_details -- another note")
    assert "note" not in r.sql and "--" not in r.sql and "/*" not in r.sql


def test_dangerous_text_inside_a_literal_is_not_executed_and_not_flagged():
    r = ok("SELECT '; DROP TABLE order_details; --' AS s FROM order_details")
    assert "DROP TABLE" in r.sql  # it is data inside a string, preserved as data


# --- rejected: tables -----------------------------------------------------
@pytest.mark.parametrize("sql,fragment", [
    ("SELECT * FROM customers", "unknown table"),
    ("SELECT * FROM order_details d JOIN secrets s ON 1=1", "unknown table"),
    ("SELECT * FROM default.order_details", "qualified"),
    ("SELECT * FROM spark_catalog.default.order_details", "qualified"),
    ("SELECT * FROM parquet.`/etc/passwd`", "qualified"),
    ("SELECT * FROM csv.`/tmp/x.csv`", "qualified"),
    ("SELECT * FROM range(1000000)", "table-valued"),
    ("SELECT * FROM order_details, customers", "unknown table"),
    ("SELECT * FROM (SELECT * FROM customers) t", "unknown table"),
])
def test_unknown_or_qualified_tables_are_rejected(sql, fragment):
    rejected(sql, fragment)


# --- rejected: functions that escape the sandbox --------------------------
@pytest.mark.parametrize("sql,name", [
    ("SELECT reflect('java.lang.System', 'getenv', 'GEMINI_API_KEY')", "reflect"),
    ("SELECT java_method('java.lang.System', 'getenv', 'GEMINI_API_KEY')", "java_method"),
    ("SELECT REFLECT ('java.lang.Runtime', 'exec')", "reflect"),
    ("SELECT try_reflect('java.lang.System', 'getenv', 'X')", "try_reflect"),
    ("SELECT input_file_name() FROM order_details", "input_file_name"),
])
def test_sandbox_escaping_functions_are_rejected(sql, name):
    rejected(sql, name)


def test_a_column_named_like_a_forbidden_function_without_a_call_is_fine():
    ok("SELECT order_id AS reflect FROM order_details")


# --- structure ---------------------------------------------------------------
@pytest.mark.parametrize("sql", ["", "   ", "\n\t", None, "-- just a comment", "/* nothing */"])
def test_empty_queries_are_rejected(sql):
    assert not check_sql(sql, TABLES).allowed


def test_garbage_and_unparseable_text_is_rejected():
    rejected("SELECT FROM WHERE")
    rejected("hello world")
    rejected("Sure! Here is the SQL: SELECT 1")


def test_overlong_query_is_rejected():
    rejected("SELECT " + "1," * 5000 + "1", "too long")


# --- LIMIT enforcement ------------------------------------------------------
def test_limit_is_added_when_missing():
    r = ok("SELECT order_id FROM order_details ORDER BY order_id", max_rows=50)
    assert r.limit_added and r.sql.rstrip().endswith("LIMIT 50")


def test_existing_small_limit_is_kept():
    r = ok("SELECT order_id FROM order_details LIMIT 5", max_rows=50)
    assert not r.limit_added and not r.limit_clamped and r.sql.rstrip().endswith("LIMIT 5")


def test_oversized_limit_is_clamped():
    r = ok("SELECT order_id FROM order_details LIMIT 100000", max_rows=50)
    assert r.limit_clamped and r.sql.rstrip().endswith("LIMIT 50")


def test_limit_inside_a_subquery_does_not_count():
    r = ok("SELECT * FROM (SELECT order_id FROM order_details LIMIT 5) t", max_rows=50)
    assert r.limit_added and r.sql.rstrip().endswith("LIMIT 50")


def test_limit_added_after_union_and_cte():
    assert ok("SELECT 1 UNION ALL SELECT 2").limit_added
    assert ok("WITH x AS (SELECT 1 a) SELECT a FROM x ORDER BY a").limit_added


def test_non_integer_limit_is_rejected():
    rejected("SELECT order_id FROM order_details LIMIT (SELECT 5)", "integer")


def test_result_reports_tables_used():
    assert ok("SELECT * FROM order_details d JOIN sales_monthly m ON 1=1").tables == ("order_details", "sales_monthly")


# --- the analysis queries written earlier must all pass -------------------
def test_all_project_analysis_queries_pass_the_guard():
    queries = sql_runner.parse_queries(io_utils.read_text(config.ANALYSIS_SQL))
    allowed = ["order_details", "sellers", "sales_monthly"]
    for q in queries.values():
        r = check_sql(q.sql, allowed)
        assert r.allowed, f"query {q.id} rejected: {r.reason}"
