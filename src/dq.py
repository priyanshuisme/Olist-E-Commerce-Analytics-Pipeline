"""Data quality checks.

Pure like silver.py / gold.py: every function takes DataFrames (plus plain
values) and returns a list of result rows (dicts). No file I/O, no config
import, no logging. Reading inputs and writing the audit table is done by
io_utils.py / pipeline.py, so this module can be reused in a notebook.

Each result row has: run_id, run_timestamp, layer, table, check_name,
expected, actual, status (PASS/FAIL), details.
"""
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Dict, List, Optional, Sequence, Tuple

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

PASS, FAIL = "PASS", "FAIL"

# Schema of the audit table (data/audit/dq_results).
AUDIT_SCHEMA = (
    "run_id string, run_timestamp timestamp, layer string, table string, check_name string,"
    " expected string, actual string, status string, details string"
)
AUDIT_COLUMNS = [f.split()[0] for f in AUDIT_SCHEMA.split(",")]

Row = Dict[str, object]


@dataclass(frozen=True)
class RunInfo:
    """Identifies one pipeline run; stamped on every result row."""
    run_id: str
    run_timestamp: datetime  # timezone-aware UTC


@dataclass(frozen=True)
class DQRules:
    """Everything the checks need to know, passed in (built from config.py)."""
    # layer -> table -> {"pk": [...], "required": [...]}  (required defaults to pk)
    table_keys: Dict[str, Dict[str, Dict[str, List[str]]]]
    # layer -> table -> {column: spark type string}
    expected_schemas: Dict[str, Dict[str, Dict[str, str]]]
    delivered_statuses: List[str]
    freshness_max_age_days: int
    freshness_reference: date
    # (child_table, child_column, parent_table, parent_column), checked on silver
    referential_rules: List[Tuple[str, str, str, str]]
    # table -> why silver legitimately has fewer rows than bronze
    recon_notes: Dict[str, str] = field(default_factory=dict)


FRESHNESS_TABLE = "orders"
FRESHNESS_COLUMN = "order_purchase_timestamp"


# --- helpers ---------------------------------------------------------------
def _result(run: RunInfo, layer: str, table: str, check: str, expected, actual, passed: bool, details: str = "") -> Row:
    """Build one audit row. expected/actual are stored as strings."""
    return {
        "run_id": run.run_id,
        "run_timestamp": run.run_timestamp,
        "layer": layer,
        "table": table,
        "check_name": check,
        "expected": str(expected),
        "actual": str(actual),
        "status": PASS if passed else FAIL,
        "details": details,
    }


def _keys(rules: DQRules, layer: str, table: str) -> Optional[Tuple[List[str], List[str]]]:
    """Return (pk, required) for a table, or None if no keys are configured."""
    spec = rules.table_keys.get(layer, {}).get(table)
    if not spec:
        return None
    pk = list(spec["pk"])
    required = list(dict.fromkeys(pk + list(spec.get("required", []))))  # pk first, no dups
    return pk, required


# --- individual checks -----------------------------------------------------
def check_count_match(run: RunInfo, layer: str, table: str, check: str, expected: int, actual: int, details: str = "") -> List[Row]:
    """Generic 'these two row counts must be equal' check."""
    return [_result(run, layer, table, check, expected, actual, expected == actual, details)]


def check_nulls(run: RunInfo, layer: str, table: str, df: DataFrame, cols: Sequence[str]) -> List[Row]:
    """One row per column: number of NULLs must be 0. A missing column FAILS."""
    present = [c for c in cols if c in df.columns]
    counts: Dict[str, int] = {}
    if present:
        agg = df.agg(*[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in present]).first()
        counts = {c: int(agg[c] or 0) for c in present}
    rows = []
    for c in cols:
        name = f"null_check:{c}"
        if c not in counts:
            rows.append(_result(run, layer, table, name, 0, "column missing", False, f"column '{c}' not found"))
        else:
            rows.append(_result(run, layer, table, name, 0, counts[c], counts[c] == 0, f"{counts[c]} NULL values"))
    return rows


def check_duplicates(run: RunInfo, layer: str, table: str, df: DataFrame, keys: Sequence[str]) -> List[Row]:
    """Rows minus distinct key combinations must be 0. Missing key column FAILS."""
    name = "duplicate_check:" + "+".join(keys)
    missing = [k for k in keys if k not in df.columns]
    if missing:
        return [_result(run, layer, table, name, 0, "key column missing", False, f"missing: {missing}")]
    total = df.count()
    distinct = df.select(*keys).distinct().count()
    dups = total - distinct
    return [_result(run, layer, table, name, 0, dups, dups == 0, f"{total} rows, {distinct} distinct keys")]


def check_schema(run: RunInfo, layer: str, table: str, df: DataFrame, expected: Dict[str, str]) -> List[Row]:
    """Column names and types must match the expected schema (order ignored)."""
    actual = {f.name: f.dataType.simpleString() for f in df.schema.fields}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    wrong = sorted(f"{c}: expected {expected[c]}, got {actual[c]}" for c in expected if c in actual and actual[c] != expected[c])
    problems = []
    if missing:
        problems.append(f"missing columns {missing}")
    if extra:
        problems.append(f"unexpected columns {extra}")
    if wrong:
        problems.append("type mismatches [" + "; ".join(wrong) + "]")
    return [_result(run, layer, table, "schema_check", f"{len(expected)} columns", f"{len(actual)} columns",
                    not problems, "; ".join(problems) if problems else "matches expected schema")]


def check_freshness(run: RunInfo, layer: str, table: str, df: DataFrame, ts_col: str,
                    max_age_days: int, reference: date) -> List[Row]:
    """Latest timestamp must be at most `max_age_days` older than `reference`."""
    name = f"freshness:{ts_col}"
    if ts_col not in df.columns:
        return [_result(run, layer, table, name, f"<= {max_age_days} days", "column missing", False, f"'{ts_col}' not found")]
    # Computed inside Spark so the result is in the session timezone (UTC),
    # not shifted by the local timezone of the Python process.
    row = df.agg(
        F.date_format(F.max(ts_col), "yyyy-MM-dd HH:mm:ss").alias("latest"),
        F.datediff(F.lit(reference.isoformat()).cast("date"), F.max(F.col(ts_col)).cast("date")).alias("age"),
    ).first()
    if row["latest"] is None:
        return [_result(run, layer, table, name, f"<= {max_age_days} days", "no data", False, "no non-null timestamps")]
    age = int(row["age"])
    return [_result(run, layer, table, name, f"<= {max_age_days} days old", f"{age} days old", age <= max_age_days,
                    f"latest {ts_col}={row['latest']}, reference date={reference.isoformat()}")]


def check_revenue_reconciliation(run: RunInfo, silver_orders: DataFrame, silver_items: DataFrame,
                                 gold_daily: DataFrame, gold_monthly: DataFrame, statuses: List[str]) -> List[Row]:
    """sum(price) of delivered orders in silver must equal gold daily and monthly revenue.

    Uses silver order_items + orders (not order_details) so the check is
    independent of the wide join it is validating. Decimals compare exactly.
    """
    delivered = silver_orders.filter(F.col("order_status").isin(statuses)).select("order_id")
    expected = silver_items.join(delivered, "order_id").agg(F.sum("price")).first()[0] or Decimal("0")
    rows = []
    for label, gdf in (("sales_daily", gold_daily), ("sales_monthly", gold_monthly)):
        actual = gdf.agg(F.sum("revenue")).first()[0] or Decimal("0")
        rows.append(_result(run, "gold", label, "revenue_reconciliation", expected, actual, expected == actual,
                            f"sum(price) of {statuses} orders in silver vs sum(revenue) in gold (diff={actual - expected})"))
    return rows


def check_referential(run: RunInfo, layer: str, child: str, child_df: DataFrame, child_col: str,
                      parent: str, parent_df: DataFrame, parent_col: str) -> List[Row]:
    """Every non-null child_col value must exist in parent.parent_col."""
    name = f"ref_integrity:{child_col}->{parent}.{parent_col}"
    for tbl, df, col in ((child, child_df, child_col), (parent, parent_df, parent_col)):
        if col not in df.columns:
            return [_result(run, layer, child, name, 0, "column missing", False, f"'{col}' not found in {tbl}")]
    parents = parent_df.select(F.col(parent_col).alias("_parent_key")).distinct()
    orphans = child_df.filter(F.col(child_col).isNotNull()).join(
        parents, F.col(child_col) == F.col("_parent_key"), "left_anti").count()
    return [_result(run, layer, child, name, 0, orphans, orphans == 0, f"{orphans} orphan rows without a matching {parent}.{parent_col}")]


def check_bronze_silver_recon(run: RunInfo, table: str, bronze_df: DataFrame, silver_df: DataFrame,
                              pk: List[str], required: List[str], note: str = "") -> List[Row]:
    """Silver rows must equal what cleaning should leave: bronze minus rows with
    NULL required keys, minus duplicates on the primary key. The expected number
    is derived from bronze itself, so the difference is explained, not assumed.
    """
    name = "count_bronze_vs_silver"
    missing = [c for c in dict.fromkeys(pk + required) if c not in bronze_df.columns]
    if missing:
        return [_result(run, "silver", table, name, "n/a", "n/a", False, f"cannot reconcile: key column(s) {missing} missing in bronze")]
    bronze_n = bronze_df.count()
    kept = bronze_df.dropna(subset=required)
    kept_n = kept.count()
    expected = kept.dropDuplicates(pk).count()
    actual = silver_df.count()
    explanation = note or "removed rows with NULL keys and duplicates on the primary key"
    return [_result(run, "silver", table, name, expected, actual, expected == actual,
                    f"{explanation}: bronze={bronze_n}, null-key rows={bronze_n - kept_n}, "
                    f"duplicate rows={kept_n - expected}, expected silver={expected}")]


def check_order_details_recon(run: RunInfo, items: DataFrame, orders: DataFrame, customers: DataFrame,
                              details: DataFrame) -> List[Row]:
    """order_details has one row per item whose order and customer exist."""
    expected = (items.join(orders.select("order_id", "customer_id"), "order_id")
                .join(customers.select("customer_id"), "customer_id").count())
    actual = details.count()
    return [_result(run, "silver", "order_details", "count_items_vs_order_details", expected, actual, expected == actual,
                    f"order_items={items.count()}; items without a matching order or customer are excluded by the inner joins")]


# --- per-table bundles -----------------------------------------------------
def _table_checks(run: RunInfo, layer: str, table: str, df: DataFrame, rules: DQRules) -> List[Row]:
    """Null checks on keys, duplicate check on the primary key, schema check."""
    out: List[Row] = []
    keys = _keys(rules, layer, table)
    if keys:
        pk, required = keys
        out += check_nulls(run, layer, table, df, required)
        out += check_duplicates(run, layer, table, df, pk)
    expected = rules.expected_schemas.get(layer, {}).get(table)
    if expected:
        out += check_schema(run, layer, table, df, expected)
    return out


def _missing_tables(run: RunInfo, layer: str, tables: Dict[str, DataFrame], rules: DQRules) -> List[Row]:
    return [_result(run, layer, t, "table_exists", "present", "missing", False, f"{layer} table '{t}' not found")
            for t in rules.expected_schemas.get(layer, {}) if t not in tables]


# --- layer-level entry points (pure) --------------------------------------
def bronze_checks(run: RunInfo, bronze: Dict[str, DataFrame], source_counts: Dict[str, int], rules: DQRules) -> List[Row]:
    """Checks to run after the bronze layer. `source_counts` = CSV record counts."""
    out = _missing_tables(run, "bronze", bronze, rules)
    for table, df in bronze.items():
        if table in source_counts:
            out += check_count_match(run, "bronze", table, "count_csv_vs_bronze", source_counts[table], df.count(),
                                     "source CSV records (independent csv parser) vs bronze rows; bronze must be unchanged")
        out += _table_checks(run, "bronze", table, df, rules)
    return out


def silver_checks(run: RunInfo, bronze: Dict[str, DataFrame], silver: Dict[str, DataFrame], rules: DQRules) -> List[Row]:
    """Checks to run after the silver layer."""
    out = _missing_tables(run, "silver", silver, rules)
    for table, df in silver.items():
        keys = _keys(rules, "silver", table)
        if table in bronze and keys:
            out += check_bronze_silver_recon(run, table, bronze[table], df, keys[0], keys[1], rules.recon_notes.get(table, ""))
        out += _table_checks(run, "silver", table, df, rules)

    if all(t in silver for t in ("order_items", "orders", "customers", "order_details")):
        out += check_order_details_recon(run, silver["order_items"], silver["orders"], silver["customers"], silver["order_details"])
    if FRESHNESS_TABLE in silver:
        out += check_freshness(run, "silver", FRESHNESS_TABLE, silver[FRESHNESS_TABLE], FRESHNESS_COLUMN,
                               rules.freshness_max_age_days, rules.freshness_reference)
    for child, ccol, parent, pcol in rules.referential_rules:
        if child in silver and parent in silver:
            out += check_referential(run, "silver", child, silver[child], ccol, parent, silver[parent], pcol)
    return out


def gold_checks(run: RunInfo, silver: Dict[str, DataFrame], gold: Dict[str, DataFrame], rules: DQRules) -> List[Row]:
    """Checks to run after the gold layer (`silver` needs orders, order_items, order_details, order_payments)."""
    out = _missing_tables(run, "gold", gold, rules)
    for table, df in gold.items():
        out += _table_checks(run, "gold", table, df, rules)

    if "sales_daily" in gold and "sales_monthly" in gold:
        out += check_revenue_reconciliation(run, silver["orders"], silver["order_items"],
                                            gold["sales_daily"], gold["sales_monthly"], rules.delivered_statuses)
    # silver -> gold counts, where gold is a straight aggregate of silver.
    delivered = silver["order_details"].filter(F.col("order_status").isin(rules.delivered_statuses))
    items_n = delivered.count()
    orders_n = delivered.select("order_id").distinct().count()
    for label in ("sales_daily", "sales_monthly"):
        if label in gold:
            sums = gold[label].agg(F.sum("items_sold"), F.sum("orders")).first()
            out += check_count_match(run, "gold", label, "silver_vs_gold_items_sold", items_n, int(sums[0] or 0),
                                     "delivered item rows in silver order_details vs sum(items_sold)")
            out += check_count_match(run, "gold", label, "silver_vs_gold_orders", orders_n, int(sums[1] or 0),
                                     "distinct delivered orders in silver vs sum(orders) (an order falls in one period)")
    if "payment_type_mix" in gold:
        ok = silver["orders"].filter(F.col("order_status").isin(rules.delivered_statuses)).select("order_id")
        pay_n = silver["order_payments"].join(ok, "order_id").count()
        got = int(gold["payment_type_mix"].agg(F.sum("payments")).first()[0] or 0)
        out += check_count_match(run, "gold", "payment_type_mix", "silver_vs_gold_payments", pay_n, got,
                                 "payments of delivered orders in silver vs sum(payments)")
    return out


# --- audit table + reporting ----------------------------------------------
def results_to_df(spark: SparkSession, rows: List[Row]) -> DataFrame:
    """Turn result rows into the audit DataFrame (writing is done by io_utils)."""
    return spark.createDataFrame([tuple(r[c] for c in AUDIT_COLUMNS) for r in rows], AUDIT_SCHEMA)


def format_failure(r: Row) -> str:
    return (f"DQ FAIL [{r['layer']}.{r['table']}] {r['check_name']}: "
            f"expected={r['expected']} actual={r['actual']} | {r['details']}")


def summarize(rows: List[Row]) -> Tuple[List[str], int]:
    """Return (printable summary lines, number of FAIL rows)."""
    lines: List[str] = []
    fails = [r for r in rows if r["status"] == FAIL]
    for layer in dict.fromkeys(r["layer"] for r in rows):
        layer_rows = [r for r in rows if r["layer"] == layer]
        n_fail = sum(r["status"] == FAIL for r in layer_rows)
        lines.append(f"{layer:<7} {len(layer_rows) - n_fail:>4} PASS  {n_fail:>3} FAIL")
    lines.append(f"TOTAL   {len(rows) - len(fails):>4} PASS  {len(fails):>3} FAIL  -> {'FAIL' if fails else 'PASS'}")
    lines += [format_failure(r) for r in fails]
    return lines, len(fails)
