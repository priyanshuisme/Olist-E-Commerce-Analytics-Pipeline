"""Bronze layer: raw CSV -> Parquet, content unchanged.

Every column stays a string (no schema inference) so bronze is a faithful copy
of the source. Typing and cleaning happen in silver.
"""
import logging

from pyspark.sql import SparkSession

import config
from src import io_utils

log = logging.getLogger(__name__)


def ingest_all(spark: SparkSession) -> None:
    """Read each of the 9 source CSVs and write it to data/bronze/<table>/."""
    log.info("=== BRONZE: start ===")
    for table, filename in config.RAW_FILES.items():
        src = config.RAW_DIR / filename
        # Reviews hold multiline quoted comments, so they need multiLine parsing.
        df = io_utils.read_csv(spark, src, multiline=table in config.MULTILINE_TABLES)
        io_utils.write_parquet(df, config.BRONZE_DIR / table, f"bronze.{table}")
    log.info("=== BRONZE: done ===")
