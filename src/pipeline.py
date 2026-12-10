"""Wiring: connects io_utils (all I/O) with the pure silver/gold transformations."""
import logging
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List

from pyspark.sql import DataFrame, SparkSession

import config
from src import dq, gold, io_utils, silver

log = logging.getLogger(__name__)


# --- data quality wiring ---------------------------------------------------
def new_run() -> dq.RunInfo:
    """Fresh run id + UTC timestamp, stamped on every DQ result of this run."""
    ts = datetime.now(timezone.utc)
    return dq.RunInfo(run_id=f"{ts:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}", run_timestamp=ts)


def build_rules() -> dq.DQRules:
    """Translate config.py into the plain-data rules object the pure checks use."""
    reference = (
        date.fromisoformat(config.FRESHNESS_REFERENCE_DATE)
        if config.FRESHNESS_REFERENCE_DATE
        else datetime.now(timezone.utc).date()
    )
    return dq.DQRules(
        table_keys=config.TABLE_KEYS,
        expected_schemas=config.EXPECTED_SCHEMAS,
        delivered_statuses=config.GOLD_ORDER_STATUSES,
        freshness_max_age_days=config.FRESHNESS_MAX_AGE_DAYS,
        freshness_reference=reference,
        referential_rules=config.REFERENTIAL_RULES,
        recon_notes=config.RECON_NOTES,
    )


def _read_existing(spark: SparkSession, base_dir: Path, names: Iterable[str]) -> Dict[str, DataFrame]:
    """Read only the tables that exist, so a missing table becomes a DQ FAIL
    (table_exists) instead of a crash."""
    return io_utils.read_tables(spark, base_dir, [n for n in names if (base_dir / n).exists()])


def run_dq(spark: SparkSession, layer: str, run: dq.RunInfo) -> List[dict]:
    """Run the DQ checks for one layer, append them to the audit table, log failures."""
    log.info("--- DQ checks: %s ---", layer)
    rules = build_rules()
    if layer == "bronze":
        bronze = _read_existing(spark, config.BRONZE_DIR, config.RAW_FILES)
        source_counts = {t: io_utils.count_csv_records(config.RAW_DIR / f) for t, f in config.RAW_FILES.items()}
        rows = dq.bronze_checks(run, bronze, source_counts, rules)
    elif layer == "silver":
        bronze = _read_existing(spark, config.BRONZE_DIR, config.RAW_FILES)
        silver_t = _read_existing(spark, config.SILVER_DIR, config.EXPECTED_SCHEMAS["silver"])
        rows = dq.silver_checks(run, bronze, silver_t, rules)
    elif layer == "gold":
        silver_t = _read_existing(
            spark, config.SILVER_DIR, ["orders", "order_items", "order_details", "order_payments"]
        )
        gold_t = _read_existing(spark, config.GOLD_DIR, config.EXPECTED_SCHEMAS["gold"])
        rows = dq.gold_checks(run, silver_t, gold_t, rules)
    else:
        raise ValueError(f"unknown layer {layer!r}")

    io_utils.append_parquet(dq.results_to_df(spark, rows), config.DQ_RESULTS_DIR, "audit.dq_results")
    failures = [r for r in rows if r["status"] == dq.FAIL]
    for r in failures:
        log.error(dq.format_failure(r))
    log.info("DQ %s: %d checks, %d passed, %d FAILED", layer, len(rows), len(rows) - len(failures), len(failures))
    return rows


def run_bronze(spark: SparkSession) -> None:
    """Raw CSV -> Parquet, content unchanged (every column stays a string)."""
    log.info("=== BRONZE: start ===")
    for table, filename in config.RAW_FILES.items():
        # Reviews hold multiline quoted comments, so they need multiLine parsing.
        df = io_utils.read_csv(
            spark, config.RAW_DIR / filename, multiline=table in config.MULTILINE_TABLES
        )
        io_utils.write_parquet(df, config.BRONZE_DIR / table, f"bronze.{table}")
    log.info("=== BRONZE: done ===")


def run_silver(spark: SparkSession) -> None:
    """Bronze Parquet -> cleaned silver tables + order_details."""
    log.info("=== SILVER: start ===")
    bronze = io_utils.read_tables(spark, config.BRONZE_DIR, config.RAW_FILES)
    rows_in = {name: df.count() for name, df in bronze.items()}

    written = io_utils.write_tables(silver.build_silver(bronze), config.SILVER_DIR, "silver")

    # The transformations are pure and cannot log, so report what cleaning
    # removed (null keys + duplicates) by comparing bronze vs silver counts.
    for name, rows_out in written.items():
        if name in rows_in:
            log.info("silver.%-18s in=%-8d out=%-8d removed=%d", name, rows_in[name], rows_out, rows_in[name] - rows_out)
    log.info("=== SILVER: done ===")


def run_gold(spark: SparkSession) -> None:
    """Silver Parquet -> gold aggregates."""
    log.info("=== GOLD: start ===")
    silver_tables = io_utils.read_tables(
        spark, config.SILVER_DIR, ["order_details", "order_payments", "orders"]
    )
    gold_tables = gold.build_gold(silver_tables, config.GOLD_ORDER_STATUSES, config.TOP_N)
    io_utils.write_tables(gold_tables, config.GOLD_DIR, "gold")
    log.info("=== GOLD: done ===")
