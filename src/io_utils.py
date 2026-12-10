"""All file I/O for the pipeline lives here (CSV / Parquet reads and writes).

The transformation modules (silver.py, gold.py) never touch the filesystem, so
in Databricks you can swap this module for spark.table()/saveAsTable() calls.
"""
import logging
from pathlib import Path
from typing import Dict, Iterable

from pyspark.sql import DataFrame, SparkSession

log = logging.getLogger(__name__)


def read_csv(spark: SparkSession, path: Path, multiline: bool = False) -> DataFrame:
    """Read a CSV with every column as string (no inference = no data changes)."""
    return (
        spark.read.option("header", True)
        .option("inferSchema", False)
        .option("encoding", "UTF-8")
        .option("multiLine", multiline)
        .option("quote", '"')
        .option("escape", '"')  # CSV convention: "" inside a quoted field
        .csv(str(path))
    )


def read_parquet(spark: SparkSession, path: Path) -> DataFrame:
    return spark.read.parquet(str(path))


def write_parquet(df: DataFrame, path: Path, name: str) -> int:
    """Write a DataFrame as Parquet (overwrite) and return/log its row count."""
    df.write.mode("overwrite").parquet(str(path))
    # Count from the written files so the logged number is what is on disk.
    rows = df.sparkSession.read.parquet(str(path)).count()
    log.info("wrote %-28s rows=%-9d -> %s", name, rows, path)
    return rows


def read_tables(spark: SparkSession, base_dir: Path, names: Iterable[str]) -> Dict[str, DataFrame]:
    """Read several Parquet tables (base_dir/<name>/) into a name -> DataFrame dict."""
    return {n: read_parquet(spark, base_dir / n) for n in names}


def write_tables(tables: Dict[str, DataFrame], base_dir: Path, layer: str) -> Dict[str, int]:
    """Write a dict of DataFrames to base_dir/<name>/; returns name -> rows written."""
    return {n: write_parquet(df, base_dir / n, f"{layer}.{n}") for n, df in tables.items()}
