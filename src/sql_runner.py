"""Run the queries in sql/analysis.sql against the silver and gold Parquet tables.

The SQL lives only in the .sql file (so it can be pasted into Databricks %sql
cells). This module parses that file, registers the Parquet tables as temp
views named after the tables, runs queries and prints results. For queries
that come in variants (8a / 8b) it also compares results, plans and timings.

Parsing, plan summarising and comparison are pure; reading files goes through
io_utils.
"""
import argparse
import contextlib
import io
import re
import statistics
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from pyspark.sql import DataFrame, SparkSession

import config
from src import io_utils
from src.spark_session import get_spark

# A query starts with a comment line:  -- QUERY 3: some title
_MARKER = re.compile(r"^--\s*QUERY\s+(\w+):\s*(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class Query:
    id: str     # "3" or "8a"
    title: str
    sql: str    # the statement including its leading comment block, no trailing ';'


# --- parsing (pure) --------------------------------------------------------
def parse_queries(text: str) -> Dict[str, Query]:
    """Split the .sql text into queries (statements end with ';')."""
    queries: Dict[str, Query] = {}
    for chunk in text.split(";"):
        m = _MARKER.search(chunk)
        if not m:
            continue  # trailing whitespace or the file header
        qid = m.group(1)
        if qid in queries:
            raise ValueError(f"duplicate query id {qid!r}")
        # Start at the marker so the file header is not part of query 1.
        queries[qid] = Query(qid, m.group(2).strip(), chunk[m.start():].strip())
    return queries


def select_queries(queries: Dict[str, Query], selector: str) -> List[Query]:
    """'3' -> query 3. '8' -> every variant of 8 (8a, 8b). '8a' -> just 8a."""
    if selector in queries:
        return [queries[selector]]
    variants = [q for q in queries.values() if re.fullmatch(rf"{re.escape(selector)}[a-z]+", q.id)]
    if not variants:
        raise KeyError(f"no query {selector!r}; available: {', '.join(queries)}")
    return variants


# --- plan helpers (pure) ---------------------------------------------------
def explain_text(df: DataFrame, mode: str = "formatted") -> str:
    """Return df.explain() output as a string instead of printing it."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode)
    return buf.getvalue()


def plan_summary(plan: str) -> Dict[str, object]:
    """Count Parquet scans and the columns each one reads, from a formatted plan."""
    # Each scan shows up twice in a formatted plan (tree line + numbered detail
    # block), so count only the numbered detail blocks: "(3) Scan parquet ..."
    scans = len(re.findall(r"^\(\d+\) Scan parquet", plan, flags=re.MULTILINE))
    cols_per_scan = []
    for schema in re.findall(r"ReadSchema: struct<(.*?)>\s*$", plan, flags=re.MULTILINE):
        # "name:type" pairs; the lookahead skips the comma inside decimal(10,2)
        cols_per_scan.append(len(re.findall(r"(?<![\w(])\w+:(?=[a-z])", schema)))
    return {"scans": scans, "columns_per_scan": cols_per_scan}


# --- execution -------------------------------------------------------------
def load_views(spark: SparkSession) -> List[str]:
    """Register every existing silver and gold Parquet table as a temp view."""
    names: List[str] = []
    for base, tables in ((config.SILVER_DIR, config.EXPECTED_SCHEMAS["silver"]),
                         (config.GOLD_DIR, config.EXPECTED_SCHEMAS["gold"])):
        present = [t for t in tables if (base / t).exists()]
        for name, df in io_utils.read_tables(spark, base, present).items():
            df.createOrReplaceTempView(name)
            names.append(name)
    return names


def run_query(spark: SparkSession, query: Query) -> DataFrame:
    return spark.sql(query.sql)


def time_query(spark: SparkSession, query: Query, runs: int = 5) -> List[float]:
    """Wall-clock seconds per run. Executes the full plan but discards the
    output (noop sink), so collecting rows to Python is not part of the timing.
    One untimed warm-up run first, so JIT and file cache affect both variants alike."""
    def once() -> float:
        start = time.perf_counter()
        run_query(spark, query).write.format("noop").mode("overwrite").save()
        return time.perf_counter() - start

    once()
    return [once() for _ in range(runs)]


def compare_variants(spark: SparkSession, variants: List[Query], runs: int = 5, show_plan: bool = False) -> List[str]:
    """Run each variant, check they return identical rows, compare plans and timings."""
    lines: List[str] = []
    results = {}
    for q in variants:
        df = run_query(spark, q)
        plan = explain_text(df)
        summary = plan_summary(plan)
        times = time_query(spark, q, runs)
        results[q.id] = [tuple(r) for r in df.collect()]
        lines.append(
            f"{q.id:<3} scans={summary['scans']} columns_read_per_scan={summary['columns_per_scan']} "
            f"time median={statistics.median(times):.2f}s min={min(times):.2f}s max={max(times):.2f}s "
            f"(runs={runs}, after 1 warm-up)  rows={len(results[q.id])}"
        )
        if show_plan:
            lines.append(f"--- plan {q.id} ---\n{plan}")
    first = variants[0].id
    same = all(results[q.id] == results[first] for q in variants[1:])
    lines.append(f"identical results across variants: {same}")
    return lines


def _print_result(spark: SparkSession, query: Query, rows: int) -> None:
    df = run_query(spark, query)
    total = df.count()
    print(f"\n=== QUERY {query.id}: {query.title} ===")
    df.show(rows, truncate=False)
    print(f"({min(rows, total)} of {total} rows shown)")


# --- CLI -------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Run Olist analysis queries from sql/analysis.sql")
    p.add_argument("--query", "-q", help="query id: 3, 8a, or 8 (all variants of 8, compared)")
    p.add_argument("--all", action="store_true", help="run every query")
    p.add_argument("--list", action="store_true", help="list available queries and exit")
    p.add_argument("--rows", type=int, default=20, help="rows to print per query (default 20)")
    p.add_argument("--runs", type=int, default=5, help="timed runs for variant comparison (default 5)")
    p.add_argument("--explain", action="store_true", help="print the formatted physical plan(s)")
    args = p.parse_args(argv)

    queries = parse_queries(io_utils.read_text(config.ANALYSIS_SQL))
    if args.list or not (args.query or args.all):
        for q in queries.values():
            print(f"{q.id:<3} {q.title}")
        return 0

    selectors = sorted({re.match(r"\d+", qid).group() for qid in queries}, key=int) if args.all else [args.query]
    spark = get_spark("olist-sql")
    spark.sparkContext.setLogLevel("ERROR")
    try:
        views = load_views(spark)
        print(f"registered views: {', '.join(views)}")
        for sel in selectors:
            chosen = select_queries(queries, sel)
            if len(chosen) > 1:  # variants of one question: compare them
                print(f"\n=== QUERY {sel}: {chosen[0].title.split(':')[0]} ({len(chosen)} variants) ===")
                print("\n".join(compare_variants(spark, chosen, args.runs, args.explain)))
                _print_result(spark, chosen[-1], args.rows)
            else:
                _print_result(spark, chosen[0], args.rows)
                if args.explain:
                    print(explain_text(run_query(spark, chosen[0])))
        return 0
    finally:
        spark.stop()
