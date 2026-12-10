"""Databricks flavour of src/io_utils.py: tables instead of file paths, Delta instead of Parquet.

This file is inlined into the notebook by build_notebook.py. It is the only
notebook code that is not shared with the local pipeline, so it is kept small
and takes everything it needs as arguments (no globals), which also lets the
tests run it locally with format="parquet" and catalog "spark_catalog".

Serverless notes: only DataFrame/SQL APIs are used (no RDDs, no SparkContext,
no cache()/persist()) and nothing is written to a local disk. Output goes to
tables; the raw CSVs are read from a Unity Catalog Volume.
"""
from typing import Dict, Iterable

from pyspark.sql import DataFrame, SparkSession


def table_name(catalog: str, schema: str, table: str) -> str:
    """Three-part Unity Catalog name: catalog.schema.table."""
    return f"{catalog}.{schema}.{table}"


def ensure_schemas(spark: SparkSession, catalog: str, schemas: Iterable[str]) -> None:
    """Create the bronze/silver/gold/audit schemas if they do not exist yet."""
    for schema in schemas:
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")


def read_csv(spark: SparkSession, path: str, multiline: bool = False) -> DataFrame:
    """Read a CSV with every column as string (no inference = no data changes).

    Same options as src/io_utils.py, so bronze is identical to the local run."""
    return (
        spark.read.option("header", True)
        .option("inferSchema", False)
        .option("encoding", "UTF-8")
        .option("multiLine", multiline)
        .option("quote", '"')
        .option("escape", '"')  # CSV convention: "" inside a quoted field
        .csv(path)
    )


def write_table(df: DataFrame, name: str, fmt: str = "delta") -> int:
    """Overwrite a table (created on first write) and return its row count.

    overwriteSchema lets a re-run replace a table whose columns changed."""
    df.write.format(fmt).mode("overwrite").option("overwriteSchema", "true").saveAsTable(name)
    # Count what was actually stored, so the logged number is what is in the table.
    return df.sparkSession.table(name).count()


def append_table(df: DataFrame, name: str, fmt: str = "delta") -> None:
    """Append rows to a table (created on first write). Used for the DQ audit history."""
    df.write.format(fmt).mode("append").saveAsTable(name)


def read_tables(spark: SparkSession, catalog: str, schema: str, names: Iterable[str]) -> Dict[str, DataFrame]:
    """Read several tables of one schema into a name -> DataFrame dict."""
    return {n: spark.table(table_name(catalog, schema, n)) for n in names}


def write_tables(tables: Dict[str, DataFrame], catalog: str, schema: str, fmt: str = "delta") -> Dict[str, int]:
    """Write a dict of DataFrames as tables of one schema; returns name -> rows written."""
    return {n: write_table(df, table_name(catalog, schema, n), fmt) for n, df in tables.items()}
