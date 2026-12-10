"""Run the generated Databricks notebook on this machine and compare it with the local pipeline.

    python databricks/validate_local.py                 # real data in data/raw
    python databricks/validate_local.py --raw some/dir

What is swapped for the local run (nothing else differs, the notebook code is unchanged):
  * the provided `spark`   -> a local SparkSession
  * VOLUME_PATH            -> the local folder with the CSVs
  * CATALOG                -> "spark_catalog" (the built-in catalog of a plain Spark install)
  * TABLE_FORMAT           -> "parquet" (Delta needs the delta-spark package and jars)
  * display()              -> DataFrame.show()

Checks: the notebook runs end to end, every %sql cell executes, data quality has no
FAIL, and (when data/silver and data/gold exist) every table has the same row count
as the local pipeline's Parquet output and gold revenue matches silver item revenue.
"""
import argparse
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import notebook_tools as nt  # noqa: E402

NOTEBOOK = HERE / "olist_pipeline.py"


def local_overrides(raw_dir: Path, tag: str) -> dict:
    """Config values for a local run. A unique tag keeps schemas from clashing with other runs."""
    return {
        "VOLUME_PATH": str(raw_dir),
        "CATALOG": "spark_catalog",
        "BRONZE_SCHEMA": f"nb_bronze_{tag}",
        "SILVER_SCHEMA": f"nb_silver_{tag}",
        "GOLD_SCHEMA": f"nb_gold_{tag}",
        "DQ_AUDIT_SCHEMA": f"nb_audit_{tag}",
        "TABLE_FORMAT": "parquet",
    }


def drop_schemas(spark, overrides: dict) -> None:
    for key in ("BRONZE_SCHEMA", "SILVER_SCHEMA", "GOLD_SCHEMA", "DQ_AUDIT_SCHEMA"):
        spark.sql(f"DROP SCHEMA IF EXISTS {overrides['CATALOG']}.{overrides[key]} CASCADE")


def compare_with_local_pipeline(spark, ns: dict) -> list:
    """Return mismatch messages between the notebook's tables and data/silver, data/gold."""
    import config
    problems = []
    for layer_dir, schema_key, tables in (
        (config.SILVER_DIR, "SILVER_SCHEMA", config.EXPECTED_SCHEMAS["silver"]),
        (config.GOLD_DIR, "GOLD_SCHEMA", config.EXPECTED_SCHEMAS["gold"]),
    ):
        for t in tables:
            if not (layer_dir / t).exists():
                continue
            local_rows = spark.read.parquet(str(layer_dir / t)).count()
            nb_rows = spark.table(ns["table_name"](ns["CATALOG"], ns[schema_key], t)).count()
            status = "ok " if local_rows == nb_rows else "BAD"
            print(f"  [{status}] {schema_key[:-7].lower():<6} {t:<34} notebook={nb_rows:<8} local pipeline={local_rows}")
            if local_rows != nb_rows:
                problems.append(f"{t}: notebook {nb_rows} rows vs local pipeline {local_rows}")
    return problems


def main() -> int:
    p = argparse.ArgumentParser(description="Run the Databricks notebook locally and compare with the local pipeline")
    p.add_argument("--raw", type=Path, default=ROOT / "data" / "raw", help="folder with the 9 CSV files")
    args = p.parse_args()

    from pyspark.sql import SparkSession

    warehouse = Path(tempfile.mkdtemp(prefix="olist_nb_warehouse_"))
    spark = (
        SparkSession.builder.master("local[*]").appName("olist-notebook-local")
        .config("spark.sql.warehouse.dir", str(warehouse))
        .config("spark.sql.shuffle.partitions", 8)
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    tag = uuid.uuid4().hex[:6]
    overrides = local_overrides(args.raw, tag)
    cells = nt.parse(NOTEBOOK.read_text(encoding="utf-8"))
    started = time.perf_counter()
    ok = True
    try:
        def announce(i, cell):
            if cell.kind != "md":
                print(f"[{time.perf_counter() - started:6.1f}s] cell {i:>2} {cell.kind:<6} {cell.title or ''}", flush=True)

        ns = nt.run_locally(spark, cells, overrides, on_cell=announce)

        print("\nData quality (from the notebook's audit rows):")
        rows = ns["ALL_DQ_ROWS"]
        failed = [r for r in rows if r["status"] == "FAIL"]
        print(f"  {len(rows)} checks, {len(rows) - len(failed)} PASS, {len(failed)} FAIL")
        ok &= not failed

        print("\n%sql cells (rows returned):")
        for title, n in ns.get("SQL_RESULTS", {}).items():
            print(f"  {n:>6}  {title}")
        ok &= len(ns.get("SQL_RESULTS", {})) == sum(c.kind == "sql" for c in cells)
        print(f"\nQuery 8 variants identical: {ns.get('IDENTICAL_8')}")
        ok &= bool(ns.get("IDENTICAL_8"))

        print("\nRow counts, notebook vs local pipeline output:")
        mismatches = compare_with_local_pipeline(spark, ns)
        ok &= not mismatches

        revenue = spark.sql(
            f"SELECT (SELECT SUM(price) FROM {ns['CATALOG']}.{ns['SILVER_SCHEMA']}.order_details WHERE order_status = 'delivered') AS silver, "
            f"(SELECT SUM(revenue) FROM {ns['CATALOG']}.{ns['GOLD_SCHEMA']}.sales_monthly) AS gold_monthly, "
            f"(SELECT SUM(revenue) FROM {ns['CATALOG']}.{ns['GOLD_SCHEMA']}.sales_daily) AS gold_daily"
        ).first()
        print(f"\nRevenue  silver={revenue['silver']}  gold monthly={revenue['gold_monthly']}  gold daily={revenue['gold_daily']}")
        ok &= revenue["silver"] == revenue["gold_monthly"] == revenue["gold_daily"]
    finally:
        drop_schemas(spark, overrides)
        spark.stop()
        shutil.rmtree(warehouse, ignore_errors=True)

    print(f"\n{'NOTEBOOK VALIDATED LOCALLY' if ok else 'VALIDATION FAILED'} in {time.perf_counter() - started:.0f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
