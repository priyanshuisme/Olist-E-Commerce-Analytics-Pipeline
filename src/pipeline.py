"""Wiring: connects io_utils (all I/O) with the pure silver/gold transformations."""
import logging

from pyspark.sql import SparkSession

import config
from src import gold, io_utils, silver

log = logging.getLogger(__name__)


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
