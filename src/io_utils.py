"""Small read/write helpers shared by every layer."""
import logging
from pathlib import Path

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
