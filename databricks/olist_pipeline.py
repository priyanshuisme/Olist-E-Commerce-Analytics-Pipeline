# Databricks notebook source
# MAGIC %md
# MAGIC # Olist e-commerce pipeline on Databricks: bronze → silver → gold, data quality, SQL analysis
# MAGIC
# MAGIC **This notebook is generated** by `databricks/build_notebook.py` from `src/silver.py`, `src/gold.py`, `src/dq.py`,
# MAGIC `config.py` and `sql/analysis.sql`, so it always matches the local pipeline. Do not edit it here: change the source
# MAGIC file, rebuild, and re-import (see `databricks/README.md`).
# MAGIC
# MAGIC **Before you run**
# MAGIC 1. Upload the 9 Olist CSV files to a Unity Catalog **Volume**.
# MAGIC 2. Edit `VOLUME_PATH` (and, if you like, the catalog and schema names) in the **Config** cell below.
# MAGIC 3. Attach **Serverless** compute and choose **Run all**.
# MAGIC
# MAGIC | Layer | What it does | Output (Delta tables) |
# MAGIC |---|---|---|
# MAGIC | Bronze | CSV files as-is, every column a string | `<catalog>.olist_bronze.*` |
# MAGIC | Silver | types, dates, de-duplication, English categories, wide `order_details` | `<catalog>.olist_silver.*` |
# MAGIC | Gold | daily/monthly sales, delivery delay, top customers/sellers, payment mix | `<catalog>.olist_gold.*` |
# MAGIC | Audit | one row per data quality check, appended on every run | `<catalog>.olist_audit.dq_results` |
# MAGIC
# MAGIC Revenue is `SUM(price)` of delivered orders. Payments are aggregated per order before the join, and the repeated
# MAGIC `order_payment_*` columns must never be summed.

# COMMAND ----------

# DBTITLE 1,Config
# ---- EDIT THIS --------------------------------------------------------------
# Folder (a Unity Catalog Volume) that holds the 9 Olist CSV files. Find it in
# Catalog Explorer: your catalog > schema > Volumes > your volume > copy the path.
VOLUME_PATH = "/Volumes/workspace/default/olist_raw"  # <-- change me

# ---- Where the Delta tables are created ---------------------------------------
# "workspace" is the default catalog in Databricks Free Edition.
CATALOG = "workspace"
BRONZE_SCHEMA = "olist_bronze"
SILVER_SCHEMA = "olist_silver"
GOLD_SCHEMA = "olist_gold"
DQ_AUDIT_SCHEMA = "olist_audit"

# ---- Usually leave as is -------------------------------------------------------
TABLE_FORMAT = "delta"  # the one storage difference from the local pipeline, which writes Parquet
FAIL_ON_DQ = False      # True: raise an error at the end if any data quality check FAILED

# COMMAND ----------

# DBTITLE 1,Setup: imports and session settings
import csv
import os
import re
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

from pyspark.sql import functions as F


def log(message: str) -> None:
    """Timestamped progress line (the pure transformation code does no logging)."""
    print(f"{datetime.now(timezone.utc):%H:%M:%S} | {message}")


# Session settings, so results match the local run. Serverless accepts only a
# short list of Spark settings and these two are on it. Each is tried on its own
# so a rejection is reported instead of stopping the notebook.
# - UTC: timestamps are parsed and truncated to dates in UTC, whatever the workspace default.
# - ANSI off: serverless defaults to ANSI mode, where a bad value in a cast or a divide by zero
#   raises an error instead of giving NULL. The pipeline relies on the NULL behaviour.
try:
    spark.conf.set("spark.sql.session.timeZone", "UTC")
except Exception as e:
    print(f"WARN: could not set the session time zone ({type(e).__name__}); using the workspace default")
try:
    spark.conf.set("spark.sql.ansi.enabled", "false")
except Exception as e:
    print(f"WARN: could not turn ANSI mode off ({type(e).__name__}); casts of bad values will raise errors")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Library code
# MAGIC
# MAGIC The next four cells define the functions the pipeline uses. They are copied from the repository (`src/silver.py`,
# MAGIC `src/gold.py`, `src/dq.py`, `config.py`) plus a small Databricks I/O adapter. They only define things, so they run
# MAGIC in a second. The pipeline starts at **Run the pipeline** below.

# COMMAND ----------

# DBTITLE 1,Library: constants from config.py
# Inlined verbatim from config.py by databricks/build_notebook.py.
# Do not edit here: change config.py and rebuild the notebook.

# --- Source files: table name -> CSV filename ------------------------------
RAW_FILES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# Tables whose CSV has multiline quoted text fields (needs multiLine parsing).
MULTILINE_TABLES = {"order_reviews"}

# --- Business rules --------------------------------------------------------
# Only orders with these statuses feed revenue and delivery gold tables.
GOLD_ORDER_STATUSES = ["delivered"]

TOP_N = 100

# --- Data quality ----------------------------------------------------------
def _schema(spec: str) -> dict:
    """'a:string,b:int' -> {'a': 'string', 'b': 'int'} (Spark type strings)."""
    # Split on commas that are not inside parentheses, so decimal(10,2) survives.
    return dict(pair.split(":", 1) for pair in re.split(r",(?![^(]*\))", spec))

def _strings(cols: str) -> dict:
    """Bronze keeps every column as string."""
    return {c: "string" for c in cols.split(",")}

# Freshness: the latest order_purchase_timestamp may be at most this many days
# older than the reference date. The Olist data is a static snapshot that ends
# on 2018-10-17, so the reference is pinned to the end of that export period;
# against today's date this check would (correctly) always fail. Set to None to
# measure against the current date, e.g. for a live feed.
FRESHNESS_MAX_AGE_DAYS = 30

FRESHNESS_REFERENCE_DATE = "2018-10-31"

# layer -> table -> primary key ("pk") and extra NOT NULL columns ("required").
TABLE_KEYS = {
    "bronze": {
        "customers": {"pk": ["customer_id"]},
        "order_items": {"pk": ["order_id", "order_item_id"]},
        "order_payments": {"pk": ["order_id", "payment_sequential"]},
        "order_reviews": {"pk": ["review_id", "order_id"]},  # review_id alone repeats in the source
        "orders": {"pk": ["order_id"]},
        "products": {"pk": ["product_id"]},
        "sellers": {"pk": ["seller_id"]},
        "category_translation": {"pk": ["product_category_name"]},
    },
    "silver": {
        "customers": {"pk": ["customer_id"]},
        "geolocation": {"pk": ["geolocation_zip_code_prefix"]},
        "order_items": {"pk": ["order_id", "order_item_id"], "required": ["product_id"]},
        "order_payments": {"pk": ["order_id", "payment_sequential"]},
        "order_reviews": {"pk": ["review_id", "order_id"]},
        "orders": {"pk": ["order_id"], "required": ["customer_id"]},
        "products": {"pk": ["product_id"]},
        "sellers": {"pk": ["seller_id"]},
        "order_details": {"pk": ["order_id", "order_item_id"], "required": ["customer_unique_id"]},
    },
    "gold": {
        "sales_daily": {"pk": ["order_date"]},
        "sales_monthly": {"pk": ["order_month"]},
        "delivery_delay_by_category_state": {"pk": ["product_category_name_english", "customer_state"]},
        "top_customers": {"pk": ["customer_unique_id"]},
        "top_sellers": {"pk": ["seller_id"]},
        "payment_type_mix": {"pk": ["payment_type"]},
    },
}

# Child column must exist in the parent table (checked on silver).
REFERENTIAL_RULES = [
    ("order_items", "order_id", "orders", "order_id"),
    ("order_items", "product_id", "products", "product_id"),
    ("order_items", "seller_id", "sellers", "seller_id"),
    ("orders", "customer_id", "customers", "customer_id"),
    ("order_payments", "order_id", "orders", "order_id"),
    ("order_reviews", "order_id", "orders", "order_id"),
]

# Why silver may legitimately have fewer rows than bronze, beyond the generic
# "NULL keys and duplicates removed" explanation.
RECON_NOTES = {
    "geolocation": "geolocation is collapsed to one centroid row per zip prefix (many source points share a prefix)",
}

EXPECTED_SCHEMAS = {
    "bronze": {
        "category_translation": _strings("product_category_name,product_category_name_english"),
        "customers": _strings("customer_id,customer_unique_id,customer_zip_code_prefix,customer_city,customer_state"),
        "geolocation": _strings("geolocation_zip_code_prefix,geolocation_lat,geolocation_lng,geolocation_city,geolocation_state"),
        "order_items": _strings("order_id,order_item_id,product_id,seller_id,shipping_limit_date,price,freight_value"),
        "order_payments": _strings("order_id,payment_sequential,payment_type,payment_installments,payment_value"),
        "order_reviews": _strings("review_id,order_id,review_score,review_comment_title,review_comment_message,review_creation_date,review_answer_timestamp"),
        "orders": _strings("order_id,customer_id,order_status,order_purchase_timestamp,order_approved_at,order_delivered_carrier_date,order_delivered_customer_date,order_estimated_delivery_date"),
        # note the source's own misspelling "lenght"; bronze keeps it, silver fixes it
        "products": _strings("product_id,product_category_name,product_name_lenght,product_description_lenght,product_photos_qty,product_weight_g,product_length_cm,product_height_cm,product_width_cm"),
        "sellers": _strings("seller_id,seller_zip_code_prefix,seller_city,seller_state"),
    },
    "silver": {
        "customers": _schema("customer_id:string,customer_unique_id:string,customer_zip_code_prefix:string,customer_city:string,customer_state:string"),
        "geolocation": _schema("geolocation_zip_code_prefix:string,geolocation_lat:double,geolocation_lng:double,geolocation_city:string,geolocation_state:string"),
        "order_details": _schema("order_id:string,product_id:string,customer_id:string,order_status:string,order_purchase_timestamp:timestamp,order_approved_at:timestamp,order_delivered_carrier_date:timestamp,order_delivered_customer_date:timestamp,order_estimated_delivery_date:timestamp,customer_unique_id:string,customer_city:string,customer_state:string,order_item_id:int,seller_id:string,shipping_limit_date:timestamp,price:decimal(10,2),freight_value:decimal(10,2),product_category_name:string,product_category_name_english:string,product_weight_g:double,order_payment_value:decimal(20,2),order_max_installments:int,order_payment_count:bigint,main_payment_type:string,delivery_days:int,delivery_delay_days:int,is_late:boolean"),
        "order_items": _schema("order_id:string,order_item_id:int,product_id:string,seller_id:string,shipping_limit_date:timestamp,price:decimal(10,2),freight_value:decimal(10,2)"),
        "order_payments": _schema("order_id:string,payment_sequential:int,payment_type:string,payment_installments:int,payment_value:decimal(10,2)"),
        "order_reviews": _schema("review_id:string,order_id:string,review_score:int,review_comment_title:string,review_comment_message:string,review_creation_date:timestamp,review_answer_timestamp:timestamp"),
        "orders": _schema("order_id:string,customer_id:string,order_status:string,order_purchase_timestamp:timestamp,order_approved_at:timestamp,order_delivered_carrier_date:timestamp,order_delivered_customer_date:timestamp,order_estimated_delivery_date:timestamp"),
        "products": _schema("product_category_name:string,product_id:string,product_name_length:int,product_description_length:int,product_photos_qty:int,product_weight_g:double,product_length_cm:double,product_height_cm:double,product_width_cm:double,product_category_name_english:string"),
        "sellers": _schema("seller_id:string,seller_zip_code_prefix:string,seller_city:string,seller_state:string"),
    },
    "gold": {
        "delivery_delay_by_category_state": _schema("product_category_name_english:string,customer_state:string,orders:bigint,avg_delivery_days:double,avg_delay_days:double,pct_late:double"),
        "payment_type_mix": _schema("payment_type:string,payments:bigint,total_value:decimal(21,2),pct_of_payments:double,pct_of_value:decimal(28,2)"),
        "sales_daily": _schema("order_date:date,orders:bigint,items_sold:bigint,revenue:decimal(21,2),freight:decimal(21,2),avg_order_value:decimal(22,2)"),
        "sales_monthly": _schema("order_month:string,orders:bigint,items_sold:bigint,revenue:decimal(21,2),freight:decimal(21,2),avg_order_value:decimal(22,2)"),
        "top_customers": _schema("customer_unique_id:string,revenue:decimal(21,2),orders:bigint,items_sold:bigint,rank:int"),
        "top_sellers": _schema("seller_id:string,revenue:decimal(21,2),orders:bigint,items_sold:bigint,rank:int"),
    },
}

# COMMAND ----------

# DBTITLE 1,Library: silver transformations
# Inlined verbatim from src/silver.py by databricks/build_notebook.py.
# Do not edit here: change src/silver.py and rebuild the notebook.

from typing import Dict, List

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

TS_FMT = "yyyy-MM-dd HH:mm:ss"  # timestamp format used by the Olist CSVs
MONEY = "decimal(10,2)"  # exact currency type (no float rounding drift)


# --- helpers ---------------------------------------------------------------
def _clean_strings(df: DataFrame) -> DataFrame:
    """Trim every string column and turn blank strings into NULL."""
    for field in df.schema.fields:
        if field.dataType.simpleString() == "string":
            c = F.trim(F.col(field.name))
            df = df.withColumn(field.name, F.when(c == "", None).otherwise(c))
    return df


def _dedupe(df: DataFrame, keys: List[str]) -> DataFrame:
    """Keep one row per key."""
    return df.dropDuplicates(keys)


def _drop_null_keys(df: DataFrame, keys: List[str]) -> DataFrame:
    """Rows without their key cannot be joined or deduped, so drop them."""
    return df.dropna(subset=keys)


# --- per-table cleaning ----------------------------------------------------
def clean_orders(df: DataFrame) -> DataFrame:
    df = _clean_strings(df)
    # Cast the 5 date columns. Nulls in delivery dates are legitimate
    # (order not yet shipped/delivered/cancelled) so they are kept.
    for c in [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]:
        df = df.withColumn(c, F.to_timestamp(F.col(c), TS_FMT))
    df = _drop_null_keys(df, ["order_id", "customer_id"])
    return _dedupe(df, ["order_id"])


def clean_order_items(df: DataFrame) -> DataFrame:
    df = _clean_strings(df)
    df = (
        df.withColumn("order_item_id", F.col("order_item_id").cast("int"))
        .withColumn("shipping_limit_date", F.to_timestamp("shipping_limit_date", TS_FMT))
        .withColumn("price", F.col("price").cast(MONEY))
        .withColumn("freight_value", F.col("freight_value").cast(MONEY))
    )
    df = _drop_null_keys(df, ["order_id", "order_item_id", "product_id"])
    return _dedupe(df, ["order_id", "order_item_id"])


def clean_customers(df: DataFrame) -> DataFrame:
    df = _clean_strings(df).withColumn("customer_state", F.upper("customer_state"))
    df = df.withColumn("customer_zip_code_prefix", F.col("customer_zip_code_prefix").cast("string"))
    df = _drop_null_keys(df, ["customer_id"])
    return _dedupe(df, ["customer_id"])


def clean_sellers(df: DataFrame) -> DataFrame:
    df = _clean_strings(df).withColumn("seller_state", F.upper("seller_state"))
    df = _drop_null_keys(df, ["seller_id"])
    return _dedupe(df, ["seller_id"])


def clean_category_translation(df: DataFrame) -> DataFrame:
    # The source file starts with a UTF-8 BOM that can leak into the first
    # column name, so strip it defensively.
    df = df.toDF(*[c.replace("﻿", "").strip() for c in df.columns])
    df = _clean_strings(df)
    df = _drop_null_keys(df, ["product_category_name"])
    return _dedupe(df, ["product_category_name"])


def clean_products(products: DataFrame, translation: DataFrame) -> DataFrame:
    df = _clean_strings(products)
    # Fix the misspelled source column names ("lenght").
    df = df.withColumnRenamed("product_name_lenght", "product_name_length")
    df = df.withColumnRenamed("product_description_lenght", "product_description_length")
    for c in ["product_name_length", "product_description_length", "product_photos_qty"]:
        df = df.withColumn(c, F.col(c).cast("int"))
    for c in ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]:
        df = df.withColumn(c, F.col(c).cast("double"))
    df = _drop_null_keys(df, ["product_id"])
    df = _dedupe(df, ["product_id"])

    # Missing category -> explicit "unknown" so it shows up in reports.
    df = df.withColumn(
        "product_category_name", F.coalesce(F.col("product_category_name"), F.lit("unknown"))
    )
    # Translate to English. Categories absent from the translation file fall
    # back to the Portuguese name instead of becoming NULL.
    tr = translation.select("product_category_name", "product_category_name_english")
    df = df.join(F.broadcast(tr), "product_category_name", "left")
    return df.withColumn(
        "product_category_name_english",
        F.coalesce(F.col("product_category_name_english"), F.col("product_category_name")),
    )


def clean_order_payments(df: DataFrame) -> DataFrame:
    df = _clean_strings(df)
    df = (
        df.withColumn("payment_sequential", F.col("payment_sequential").cast("int"))
        .withColumn("payment_installments", F.col("payment_installments").cast("int"))
        .withColumn("payment_value", F.col("payment_value").cast(MONEY))
    )
    df = _drop_null_keys(df, ["order_id", "payment_sequential"])
    return _dedupe(df, ["order_id", "payment_sequential"])


def clean_order_reviews(df: DataFrame) -> DataFrame:
    df = _clean_strings(df)
    df = (
        df.withColumn("review_score", F.col("review_score").cast("int"))
        .withColumn("review_creation_date", F.to_timestamp("review_creation_date", TS_FMT))
        .withColumn("review_answer_timestamp", F.to_timestamp("review_answer_timestamp", TS_FMT))
    )
    df = _drop_null_keys(df, ["review_id", "order_id"])
    # review_id repeats across orders in the source, so the key is the pair.
    return _dedupe(df, ["review_id", "order_id"])


def clean_geolocation(df: DataFrame) -> DataFrame:
    df = _clean_strings(df)
    df = df.withColumn("geolocation_lat", F.col("geolocation_lat").cast("double")).withColumn(
        "geolocation_lng", F.col("geolocation_lng").cast("double")
    )
    df = _drop_null_keys(df, ["geolocation_zip_code_prefix"])
    # ~1M rows with many points per zip prefix -> one centroid row per prefix.
    return df.groupBy("geolocation_zip_code_prefix").agg(
        F.avg("geolocation_lat").alias("geolocation_lat"),
        F.avg("geolocation_lng").alias("geolocation_lng"),
        F.min("geolocation_city").alias("geolocation_city"),
        F.min(F.upper("geolocation_state")).alias("geolocation_state"),
    )


# --- wide table ------------------------------------------------------------
def payments_by_order(payments: DataFrame) -> DataFrame:
    """Collapse payments to one row per order.

    Joining raw payments onto order items would repeat each item once per
    payment row and inflate any revenue sum, so aggregate first.
    """
    # Main payment type = the type that paid the most for that order.
    w = Window.partitionBy("order_id").orderBy(F.col("payment_value").desc(), "payment_sequential")
    main = (
        payments.withColumn("rn", F.row_number().over(w))
        .filter("rn = 1")
        .select("order_id", F.col("payment_type").alias("main_payment_type"))
    )
    totals = payments.groupBy("order_id").agg(
        F.sum("payment_value").alias("order_payment_value"),
        F.max("payment_installments").alias("order_max_installments"),
        F.count("*").alias("order_payment_count"),
    )
    return totals.join(main, "order_id")


def build_order_details(
    orders: DataFrame,
    items: DataFrame,
    customers: DataFrame,
    products: DataFrame,
    payments: DataFrame,
) -> DataFrame:
    """One row per order item with order, customer, product and payment info.

    NOTE: the order_payment_* columns repeat on every item of an order, so do
    not sum them across rows. Use price / freight_value for revenue.
    """
    cust = customers.select(
        "customer_id", "customer_unique_id", "customer_city", "customer_state"
    )
    prod = products.select(
        "product_id", "product_category_name", "product_category_name_english", "product_weight_g"
    )
    df = (
        orders.join(cust, "customer_id", "inner")  # every order needs a customer
        .join(items, "order_id", "inner")  # orders without items are not sales
        .join(prod, "product_id", "left")  # keep the item even if product is missing
        .join(payments_by_order(payments), "order_id", "left")
    )
    df = df.withColumn(
        "product_category_name_english",
        F.coalesce(F.col("product_category_name_english"), F.lit("unknown")),
    )
    # Delivery metrics. Without a delivered date there is nothing to measure:
    # all three stay NULL (never 0 / false), so averages and % late only ever
    # see orders that really arrived.
    delivered = F.col("order_delivered_customer_date")
    estimated = F.col("order_estimated_delivery_date")
    has_delivery = delivered.isNotNull()
    delay = F.datediff(delivered, estimated)
    df = (
        df.withColumn(
            "delivery_days",
            F.when(has_delivery, F.datediff(delivered, F.col("order_purchase_timestamp"))),
        )
        .withColumn("delivery_delay_days", F.when(has_delivery, delay))
        .withColumn("is_late", F.when(has_delivery & estimated.isNotNull(), delay > 0))
    )
    return df


# --- whole-layer transformation -------------------------------------------
def build_silver(bronze: Dict[str, DataFrame]) -> Dict[str, DataFrame]:
    """Transform all bronze tables into silver tables (pure, no I/O).

    `bronze` maps table name -> DataFrame (keys of config.RAW_FILES). The
    returned dict maps silver table name -> DataFrame, including `order_details`.
    """
    orders = clean_orders(bronze["orders"])
    items = clean_order_items(bronze["order_items"])
    customers = clean_customers(bronze["customers"])
    sellers = clean_sellers(bronze["sellers"])
    translation = clean_category_translation(bronze["category_translation"])
    products = clean_products(bronze["products"], translation)
    payments = clean_order_payments(bronze["order_payments"])
    reviews = clean_order_reviews(bronze["order_reviews"])
    geolocation = clean_geolocation(bronze["geolocation"])
    details = build_order_details(orders, items, customers, products, payments)
    return {
        "orders": orders,
        "order_items": items,
        "customers": customers,
        "sellers": sellers,
        "products": products,
        "order_payments": payments,
        "order_reviews": reviews,
        "geolocation": geolocation,
        "order_details": details,
    }

# COMMAND ----------

# DBTITLE 1,Library: gold aggregations
# Inlined verbatim from src/gold.py by databricks/build_notebook.py.
# Do not edit here: change src/gold.py and rebuild the notebook.

from typing import Dict, List

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

# Pure transformations only: no file I/O, config or logging (see io_utils.py
# and pipeline.py), so this module can be reused as is in a Databricks notebook.


def _filter_status(df: DataFrame, statuses: List[str]) -> DataFrame:
    return df.filter(F.col("order_status").isin(statuses))


def _sales_by(details: DataFrame, period_col, period_name: str) -> DataFrame:
    """Orders, items, revenue, freight and AOV grouped by a period expression."""
    return (
        details.withColumn(period_name, period_col)
        .groupBy(period_name)
        .agg(
            F.countDistinct("order_id").alias("orders"),
            F.count("*").alias("items_sold"),
            F.round(F.sum("price"), 2).alias("revenue"),
            F.round(F.sum("freight_value"), 2).alias("freight"),
        )
        # Average order value = item revenue per distinct order.
        .withColumn("avg_order_value", F.round(F.col("revenue") / F.col("orders"), 2))
        .orderBy(period_name)
    )


def sales_daily(details: DataFrame, statuses: List[str]) -> DataFrame:
    d = _filter_status(details, statuses)
    return _sales_by(d, F.to_date("order_purchase_timestamp"), "order_date")


def sales_monthly(details: DataFrame, statuses: List[str]) -> DataFrame:
    d = _filter_status(details, statuses)
    return _sales_by(d, F.date_format("order_purchase_timestamp", "yyyy-MM"), "order_month")


def delivery_delay_by_category_state(details: DataFrame, statuses: List[str]) -> DataFrame:
    d = _filter_status(details, statuses).filter(F.col("delivery_days").isNotNull())
    # An order with several items of one category must count once, otherwise
    # big multi-item orders would weigh more than single-item ones.
    d = d.dropDuplicates(["order_id", "product_category_name_english"])
    return (
        d.groupBy("product_category_name_english", "customer_state")
        .agg(
            F.count("*").alias("orders"),
            F.round(F.avg("delivery_days"), 2).alias("avg_delivery_days"),
            F.round(F.avg("delivery_delay_days"), 2).alias("avg_delay_days"),
            # Negative delay = arrived early, so "late" means delay > 0.
            F.round(100 * F.avg(F.col("is_late").cast("int")), 2).alias("pct_late"),
        )
        .orderBy(F.col("avg_delay_days").desc())
    )


def _top_by_revenue(details: DataFrame, key: str, n: int) -> DataFrame:
    agg = details.groupBy(key).agg(
        F.round(F.sum("price"), 2).alias("revenue"),
        F.countDistinct("order_id").alias("orders"),
        F.count("*").alias("items_sold"),
    )
    top = agg.orderBy(F.col("revenue").desc()).limit(n)
    # Rank on the already-limited set (<= n rows), so one partition is fine.
    return top.withColumn("rank", F.row_number().over(Window.orderBy(F.col("revenue").desc())))


def top_customers(details: DataFrame, statuses: List[str], n: int) -> DataFrame:
    # customer_unique_id identifies a person; customer_id changes per order.
    return _top_by_revenue(_filter_status(details, statuses), "customer_unique_id", n)


def top_sellers(details: DataFrame, statuses: List[str], n: int) -> DataFrame:
    return _top_by_revenue(_filter_status(details, statuses), "seller_id", n)


def payment_type_mix(payments: DataFrame, orders: DataFrame, statuses: List[str]) -> DataFrame:
    """Share of payments by type, from the payments table (no item fan-out)."""
    ok = _filter_status(orders, statuses).select("order_id")
    p = payments.join(ok, "order_id", "inner")
    agg = p.groupBy("payment_type").agg(
        F.count("*").alias("payments"),
        F.round(F.sum("payment_value"), 2).alias("total_value"),
    )
    total = Window.partitionBy()  # whole table; only a handful of rows
    return (
        agg.withColumn("pct_of_payments", F.round(100 * F.col("payments") / F.sum("payments").over(total), 2))
        .withColumn("pct_of_value", F.round(100 * F.col("total_value") / F.sum("total_value").over(total), 2))
        .orderBy(F.col("total_value").desc())
    )


def build_gold(
    silver: Dict[str, DataFrame], statuses: List[str], top_n: int
) -> Dict[str, DataFrame]:
    """Build every gold table from silver tables (pure, no I/O).

    `silver` needs the keys order_details, order_payments and orders.
    """
    details, payments, orders = silver["order_details"], silver["order_payments"], silver["orders"]
    return {
        "sales_daily": sales_daily(details, statuses),
        "sales_monthly": sales_monthly(details, statuses),
        "delivery_delay_by_category_state": delivery_delay_by_category_state(details, statuses),
        "top_customers": top_customers(details, statuses, top_n),
        "top_sellers": top_sellers(details, statuses, top_n),
        "payment_type_mix": payment_type_mix(payments, orders, statuses),
    }

# COMMAND ----------

# DBTITLE 1,Library: data quality checks
# Inlined verbatim from src/dq.py by databricks/build_notebook.py.
# Do not edit here: change src/dq.py and rebuild the notebook.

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

# COMMAND ----------

# DBTITLE 1,Library: Databricks I/O (Delta tables)
# Inlined verbatim from databricks/dbx_io.py and src/io_utils.py by databricks/build_notebook.py.
# Do not edit here: change databricks/dbx_io.py and src/io_utils.py and rebuild the notebook.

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


def count_csv_records(path: Path) -> int:
    """Count data records (header excluded) with Python's csv module.

    Deliberately NOT Spark: bronze is read by Spark's CSV parser, so counting
    with a second, independent parser makes the source-vs-bronze check a real
    cross-check. It also handles quoted fields that contain newlines.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        return sum(1 for row in reader if row)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run the pipeline
# MAGIC
# MAGIC Each layer reads the previous layer's **Delta tables**, writes its own, and is followed by its data quality checks.
# MAGIC Every check result is appended to `olist_audit.dq_results` with a run id, so history accumulates across runs.

# COMMAND ----------

# DBTITLE 1,Preflight: check files, create schemas, start run
# Fail early, with a clear message, if the CSVs are not where VOLUME_PATH says.
missing = [f for f in RAW_FILES.values() if not os.path.isfile(os.path.join(VOLUME_PATH, f))]
if missing:
    raise FileNotFoundError(
        f"Missing in {VOLUME_PATH}: {', '.join(missing)}. Upload the 9 Olist CSV files to that Volume "
        "and check VOLUME_PATH in the Config cell."
    )

# One schema per layer (a no-op if they already exist).
ensure_schemas(spark, CATALOG, [BRONZE_SCHEMA, SILVER_SCHEMA, GOLD_SCHEMA, DQ_AUDIT_SCHEMA])

# Identify this run; stamped on every data quality result.
_started = datetime.now(timezone.utc)
RUN = RunInfo(run_id=f"{_started:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}", run_timestamp=_started)

# The rules the checks need, built from the constants above (same as src/pipeline.py).
RULES = DQRules(
    table_keys=TABLE_KEYS,
    expected_schemas=EXPECTED_SCHEMAS,
    delivered_statuses=GOLD_ORDER_STATUSES,
    freshness_max_age_days=FRESHNESS_MAX_AGE_DAYS,
    freshness_reference=(
        date.fromisoformat(FRESHNESS_REFERENCE_DATE) if FRESHNESS_REFERENCE_DATE else _started.date()
    ),
    referential_rules=REFERENTIAL_RULES,
    recon_notes=RECON_NOTES,
)

AUDIT_TABLE = table_name(CATALOG, DQ_AUDIT_SCHEMA, "dq_results")
ALL_DQ_ROWS = []


def record_dq(layer: str, rows: list) -> None:
    """Append one layer's check results to the audit table and print the failures."""
    append_table(results_to_df(spark, rows), AUDIT_TABLE, TABLE_FORMAT)
    ALL_DQ_ROWS.extend(rows)
    failures = [r for r in rows if r["status"] == FAIL]
    for r in failures:
        print(format_failure(r))
    log(f"DQ {layer}: {len(rows)} checks, {len(rows) - len(failures)} passed, {len(failures)} FAILED")


log(f"run {RUN.run_id}: reading from {VOLUME_PATH}, writing {TABLE_FORMAT} tables to catalog '{CATALOG}'")

# COMMAND ----------

# DBTITLE 1,Bronze: CSV to Delta
# BRONZE: raw CSV -> Delta table, content unchanged (every column stays a string).
log("=== BRONZE ===")
for table, filename in RAW_FILES.items():
    # Reviews hold multiline quoted comments, so they need multiLine parsing.
    df = read_csv(spark, os.path.join(VOLUME_PATH, filename), multiline=table in MULTILINE_TABLES)
    rows = write_table(df, table_name(CATALOG, BRONZE_SCHEMA, table), TABLE_FORMAT)
    log(f"bronze.{table:<22} rows={rows}")

# COMMAND ----------

# DBTITLE 1,Data quality: bronze
# Data quality after bronze: row counts must match the source files.
bronze = read_tables(spark, CATALOG, BRONZE_SCHEMA, RAW_FILES)

# The source count uses Python's csv module, an independent parser, so the check
# is a real cross-check of Spark's CSV reader. Volumes can be read like local files.
source_counts = {}
for table, filename in RAW_FILES.items():
    try:
        source_counts[table] = count_csv_records(os.path.join(VOLUME_PATH, filename))
    except OSError as e:
        print(f"WARN: cannot count records of {filename} with the csv module ({e}); skipping its count check")

record_dq("bronze", bronze_checks(RUN, bronze, source_counts, RULES))

# COMMAND ----------

# DBTITLE 1,Silver: clean and join
# SILVER: types, dates, de-duplication, English categories, and the wide order_details table.
log("=== SILVER ===")
bronze = read_tables(spark, CATALOG, BRONZE_SCHEMA, RAW_FILES)
rows_in = {name: df.count() for name, df in bronze.items()}

written = write_tables(build_silver(bronze), CATALOG, SILVER_SCHEMA, TABLE_FORMAT)

# The transformations are pure and cannot log, so report what cleaning removed
# (null keys + duplicates) by comparing bronze with silver row counts.
for name, rows_out in written.items():
    if name in rows_in:
        log(f"silver.{name:<20} in={rows_in[name]:<8} out={rows_out:<8} removed={rows_in[name] - rows_out}")
    else:
        log(f"silver.{name:<20} out={rows_out}")

# COMMAND ----------

# DBTITLE 1,Data quality: silver
# Data quality after silver: bronze vs silver counts (with the expected differences),
# keys, nulls, duplicates, schema, freshness and referential integrity.
bronze = read_tables(spark, CATALOG, BRONZE_SCHEMA, RAW_FILES)
silver_tables = read_tables(spark, CATALOG, SILVER_SCHEMA, EXPECTED_SCHEMAS["silver"])
record_dq("silver", silver_checks(RUN, bronze, silver_tables, RULES))

# COMMAND ----------

# DBTITLE 1,Gold: aggregates
# GOLD: business aggregates over delivered orders.
log("=== GOLD ===")
silver_inputs = read_tables(spark, CATALOG, SILVER_SCHEMA, ["order_details", "order_payments", "orders"])
gold_tables = build_gold(silver_inputs, GOLD_ORDER_STATUSES, TOP_N)
write_tables(gold_tables, CATALOG, GOLD_SCHEMA, TABLE_FORMAT)
for name, df in gold_tables.items():
    log(f"gold.{name:<34} rows={spark.table(table_name(CATALOG, GOLD_SCHEMA, name)).count()}")

# COMMAND ----------

# DBTITLE 1,Data quality: gold
# Data quality after gold: gold must reconcile with silver, and revenue must add up.
silver_inputs = read_tables(spark, CATALOG, SILVER_SCHEMA, ["orders", "order_items", "order_details", "order_payments"])
gold_stored = read_tables(spark, CATALOG, GOLD_SCHEMA, EXPECTED_SCHEMAS["gold"])
record_dq("gold", gold_checks(RUN, silver_inputs, gold_stored, RULES))

# COMMAND ----------

# DBTITLE 1,Data quality: summary
# Data quality summary for this run.
summary_lines, n_failed = summarize(ALL_DQ_ROWS)
print("\n".join(summary_lines))

audit_run = spark.table(AUDIT_TABLE).where(F.col("run_id") == RUN.run_id)
display(audit_run.groupBy("layer", "status").count().orderBy("layer", "status"))
display(audit_run.where(F.col("status") == "FAIL"))  # empty when every check passed

if FAIL_ON_DQ and n_failed:
    raise AssertionError(f"{n_failed} data quality check(s) FAILED (run {RUN.run_id}); see {AUDIT_TABLE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## SQL analysis
# MAGIC
# MAGIC The queries below are copied from `sql/analysis.sql`, one per cell, and run against the silver and gold Delta tables.
# MAGIC The next cell registers those tables as temporary views named after the tables (`order_details`, `sales_monthly`,
# MAGIC `sellers`, ...), so the SQL is exactly the same as in the local project. Each query starts with a comment that explains
# MAGIC the business question and why the technique was chosen.

# COMMAND ----------

# DBTITLE 1,Register tables as views
# Make the tables addressable by their short names, as the queries expect.
for _schema_name, _tables in [(SILVER_SCHEMA, EXPECTED_SCHEMAS["silver"]), (GOLD_SCHEMA, EXPECTED_SCHEMAS["gold"])]:
    for _table in _tables:
        spark.table(table_name(CATALOG, _schema_name, _table)).createOrReplaceTempView(_table)
log("registered views: " + ", ".join([*EXPECTED_SCHEMAS["silver"], *EXPECTED_SCHEMAS["gold"]]))

# COMMAND ----------

# DBTITLE 1,Query 1: Top 3 product categories by revenue within each customer state
# MAGIC %sql
# MAGIC -- QUERY 1: Top 3 product categories by revenue within each customer state
# MAGIC -- Business question: In each state, which categories bring in the most
# MAGIC --   revenue? Useful for regional assortment and marketing decisions.
# MAGIC -- Technique: ROW_NUMBER() OVER (PARTITION BY state ORDER BY revenue DESC)
# MAGIC --   ranks categories separately inside each state, then we keep rank <= 3.
# MAGIC --   A plain LIMIT cannot do "top N per group". ROW_NUMBER always returns
# MAGIC --   exactly 3 rows per state (RANK could return more on ties), and the
# MAGIC --   category name is a tie-breaker so results are deterministic.
# MAGIC -- NULL handling: no delivery columns are used. Orders that were not
# MAGIC --   delivered are excluded, so cancelled orders do not count as revenue.
# MAGIC WITH category_revenue AS (
# MAGIC     SELECT customer_state,
# MAGIC            product_category_name_english AS category,
# MAGIC            SUM(price)                    AS revenue
# MAGIC     FROM order_details
# MAGIC     WHERE order_status = 'delivered'
# MAGIC     GROUP BY customer_state, product_category_name_english
# MAGIC ),
# MAGIC ranked AS (
# MAGIC     SELECT customer_state,
# MAGIC            category,
# MAGIC            revenue,
# MAGIC            ROW_NUMBER() OVER (
# MAGIC                PARTITION BY customer_state
# MAGIC                ORDER BY revenue DESC, category
# MAGIC            ) AS category_rank
# MAGIC     FROM category_revenue
# MAGIC )
# MAGIC SELECT customer_state, category, revenue, category_rank
# MAGIC FROM ranked
# MAGIC WHERE category_rank <= 3
# MAGIC ORDER BY customer_state, category_rank

# COMMAND ----------

# DBTITLE 1,Query 2: Month-over-month revenue growth %
# MAGIC %sql
# MAGIC -- QUERY 2: Month-over-month revenue growth %
# MAGIC -- Business question: Is the business growing, and how fast month to month?
# MAGIC -- Technique: LAG() looks at the previous row's value without a self-join.
# MAGIC --   Growth % = (this month - previous month) / previous month * 100.
# MAGIC --   NULLIF avoids division by zero. The first month has no previous month, so
# MAGIC --   its growth is NULL (not 0).
# MAGIC --   The data has a gap (no 2016-11 row), so LAG would compare 2016-12 with
# MAGIC --   2016-10. Growth is only reported when the previous row really is the
# MAGIC --   immediately preceding calendar month. Early 2016 months are tiny
# MAGIC --   (1 to 300 orders) so their percentages are huge and not meaningful.
# MAGIC -- NULL handling: sales_monthly already counts delivered orders only and has
# MAGIC --   no delivery columns.
# MAGIC WITH monthly AS (
# MAGIC     SELECT order_month,
# MAGIC            revenue,
# MAGIC            LAG(order_month) OVER (ORDER BY order_month) AS prev_month,
# MAGIC            LAG(revenue)     OVER (ORDER BY order_month) AS prev_revenue
# MAGIC     FROM sales_monthly
# MAGIC )
# MAGIC SELECT order_month,
# MAGIC        revenue,
# MAGIC        prev_month,
# MAGIC        prev_revenue,
# MAGIC        CASE
# MAGIC            WHEN prev_month IS NOT NULL
# MAGIC             AND months_between(to_date(concat(order_month, '-01')),
# MAGIC                                to_date(concat(prev_month,  '-01'))) = 1
# MAGIC            THEN ROUND(100 * (revenue - prev_revenue) / NULLIF(prev_revenue, 0), 2)
# MAGIC        END AS mom_growth_pct
# MAGIC FROM monthly
# MAGIC ORDER BY order_month

# COMMAND ----------

# DBTITLE 1,Query 3: Running total of monthly revenue and 3-month moving average
# MAGIC %sql
# MAGIC -- QUERY 3: Running total of monthly revenue and 3-month moving average
# MAGIC -- Business question: What is cumulative revenue to date, and what is the
# MAGIC --   smoothed trend once month-to-month noise is removed?
# MAGIC -- Technique: window frames. SUM() with ROWS BETWEEN UNBOUNDED PRECEDING AND
# MAGIC --   CURRENT ROW accumulates from the first month. AVG() with ROWS BETWEEN 2
# MAGIC --   PRECEDING AND CURRENT ROW averages this month and the two before it. ROWS
# MAGIC --   counts physical rows, which is what we want here. (The frame covers the
# MAGIC --   previous 3 rows, which skips the missing 2016-11, so early 2016 is not
# MAGIC --   a clean calendar window.) The moving average stays NULL until three months
# MAGIC --   are available, so a partial window is never shown as a 3-month average.
# MAGIC -- NULL handling: no delivery columns are used.
# MAGIC SELECT order_month,
# MAGIC        revenue,
# MAGIC        SUM(revenue) OVER (
# MAGIC            ORDER BY order_month
# MAGIC            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
# MAGIC        ) AS running_total,
# MAGIC        CASE
# MAGIC            WHEN COUNT(*) OVER (
# MAGIC                     ORDER BY order_month
# MAGIC                     ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) = 3
# MAGIC            THEN ROUND(AVG(revenue) OVER (
# MAGIC                     ORDER BY order_month
# MAGIC                     ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2)
# MAGIC        END AS moving_avg_3m
# MAGIC FROM sales_monthly
# MAGIC ORDER BY order_month

# COMMAND ----------

# DBTITLE 1,Query 4: Customers whose average delivery delay exceeded the overall average
# MAGIC %sql
# MAGIC -- QUERY 4: Customers whose average delivery delay exceeded the overall average
# MAGIC -- Business question: Which customers had a worse than typical delivery
# MAGIC --   experience? (Candidates for apology vouchers or service follow-up.)
# MAGIC -- Technique: CTEs build the answer in readable steps. order_delays is one row
# MAGIC --   per delivered order, so a 5-item order does not outweigh a 1-item order.
# MAGIC --   per_customer averages that per customer, overall is the benchmark, and the
# MAGIC --   final CROSS JOIN against the one-row benchmark filters customers above it.
# MAGIC --   Delay is days after the estimated date, so negative means early. The
# MAGIC --   overall average is therefore usually below zero.
# MAGIC -- NULL handling: orders without a delivered date have a NULL delay and are
# MAGIC --   excluded up front (IS NOT NULL), so they affect neither a customer's
# MAGIC --   average nor the overall benchmark.
# MAGIC WITH order_delays AS (
# MAGIC     SELECT DISTINCT customer_unique_id, order_id, delivery_delay_days
# MAGIC     FROM order_details
# MAGIC     WHERE order_status = 'delivered'
# MAGIC       AND delivery_delay_days IS NOT NULL
# MAGIC ),
# MAGIC overall AS (
# MAGIC     SELECT AVG(delivery_delay_days) AS overall_avg_delay_days
# MAGIC     FROM order_delays
# MAGIC ),
# MAGIC per_customer AS (
# MAGIC     SELECT customer_unique_id,
# MAGIC            COUNT(*)                   AS delivered_orders,
# MAGIC            AVG(delivery_delay_days)   AS avg_delay_days
# MAGIC     FROM order_delays
# MAGIC     GROUP BY customer_unique_id
# MAGIC )
# MAGIC SELECT c.customer_unique_id,
# MAGIC        c.delivered_orders,
# MAGIC        ROUND(c.avg_delay_days, 2)                            AS avg_delay_days,
# MAGIC        ROUND(o.overall_avg_delay_days, 2)                    AS overall_avg_delay_days,
# MAGIC        ROUND(c.avg_delay_days - o.overall_avg_delay_days, 2) AS delay_vs_overall_days
# MAGIC FROM per_customer c
# MAGIC CROSS JOIN overall o
# MAGIC WHERE c.avg_delay_days > o.overall_avg_delay_days
# MAGIC ORDER BY delay_vs_overall_days DESC, c.customer_unique_id

# COMMAND ----------

# DBTITLE 1,Query 5: Seller states ranked by late-delivery rate
# MAGIC %sql
# MAGIC -- QUERY 5: Seller states ranked by late-delivery rate
# MAGIC -- Business question: Which seller regions struggle most to deliver on time?
# MAGIC -- Technique: a CTE reduces order_details to one row per (order, seller) with
# MAGIC --   its lateness flag. A JOIN to the sellers table brings in seller_state,
# MAGIC --   which order_details does not have. RANK() orders the states by late rate.
# MAGIC --   States with fewer than 100 deliveries are dropped (HAVING), because a
# MAGIC --   rate over a handful of orders is noise.
# MAGIC -- NULL handling: is_late is NULL when there is no delivered date. Those rows
# MAGIC --   are excluded (IS NOT NULL), so the rate is late deliveries divided by
# MAGIC --   deliveries with a known outcome.
# MAGIC WITH seller_deliveries AS (
# MAGIC     SELECT DISTINCT order_id, seller_id, is_late
# MAGIC     FROM order_details
# MAGIC     WHERE order_status = 'delivered'
# MAGIC       AND is_late IS NOT NULL
# MAGIC ),
# MAGIC state_rates AS (
# MAGIC     SELECT s.seller_state,
# MAGIC            COUNT(*)                                   AS deliveries,
# MAGIC            SUM(CASE WHEN d.is_late THEN 1 ELSE 0 END) AS late_deliveries
# MAGIC     FROM seller_deliveries d
# MAGIC     JOIN sellers s ON d.seller_id = s.seller_id
# MAGIC     GROUP BY s.seller_state
# MAGIC     HAVING COUNT(*) >= 100
# MAGIC )
# MAGIC SELECT RANK() OVER (ORDER BY late_deliveries / deliveries DESC) AS late_rank,
# MAGIC        seller_state,
# MAGIC        deliveries,
# MAGIC        late_deliveries,
# MAGIC        ROUND(100 * late_deliveries / deliveries, 2)             AS late_rate_pct
# MAGIC FROM state_rates
# MAGIC ORDER BY late_rank, seller_state

# COMMAND ----------

# DBTITLE 1,Query 6: Customer repeat purchase analysis
# MAGIC %sql
# MAGIC -- QUERY 6: Customer repeat purchase analysis
# MAGIC -- Business question: How many customers come back, and how long do they take
# MAGIC --   to place a second order?
# MAGIC -- Technique: window functions over customer_unique_id (a person, unlike
# MAGIC --   customer_id which changes with every order). ROW_NUMBER numbers each
# MAGIC --   customer's orders by time, LEAD fetches the next order's timestamp, and
# MAGIC --   COUNT() OVER gives the customer's total orders. Keeping only order 1
# MAGIC --   yields one row per customer with first order date, order count and days
# MAGIC --   to the second order, with no self-join.
# MAGIC --   Orders are de-duplicated first (order_details has one row per item) and
# MAGIC --   cancelled/unavailable orders are ignored because they were never real
# MAGIC --   purchases.
# MAGIC -- NULL handling: a one-order customer has no second order, so days_to_second_order
# MAGIC --   is NULL (not 0). Delivery delay columns are not used here.
# MAGIC WITH customer_orders AS (
# MAGIC     SELECT DISTINCT customer_unique_id, order_id, order_purchase_timestamp
# MAGIC     FROM order_details
# MAGIC     WHERE order_status NOT IN ('canceled', 'unavailable')
# MAGIC ),
# MAGIC sequenced AS (
# MAGIC     SELECT customer_unique_id,
# MAGIC            order_purchase_timestamp,
# MAGIC            ROW_NUMBER() OVER (PARTITION BY customer_unique_id
# MAGIC                               ORDER BY order_purchase_timestamp, order_id) AS order_seq,
# MAGIC            LEAD(order_purchase_timestamp) OVER (PARTITION BY customer_unique_id
# MAGIC                               ORDER BY order_purchase_timestamp, order_id) AS next_order_timestamp,
# MAGIC            COUNT(*) OVER (PARTITION BY customer_unique_id)                 AS number_of_orders
# MAGIC     FROM customer_orders
# MAGIC )
# MAGIC SELECT customer_unique_id,
# MAGIC        CAST(order_purchase_timestamp AS DATE)                    AS first_order_date,
# MAGIC        number_of_orders,
# MAGIC        DATEDIFF(next_order_timestamp, order_purchase_timestamp)  AS days_to_second_order
# MAGIC FROM sequenced
# MAGIC WHERE order_seq = 1
# MAGIC ORDER BY number_of_orders DESC, days_to_second_order ASC NULLS LAST, customer_unique_id

# COMMAND ----------

# DBTITLE 1,Query 7: Revenue contribution by category with cumulative % (Pareto 80/20)
# MAGIC %sql
# MAGIC -- QUERY 7: Revenue contribution by category with cumulative % (Pareto 80/20)
# MAGIC -- Business question: How concentrated is revenue? Do a few categories carry
# MAGIC --   most of it?
# MAGIC -- Technique: each category's share is its revenue divided by the grand total
# MAGIC --   (SUM() OVER () is a window over the whole table, no subquery needed). A
# MAGIC --   running SUM() of the shares, in descending revenue order, gives the
# MAGIC --   cumulative %. A category is class A when the cumulative share BEFORE it
# MAGIC --   is still under 80%, i.e. it is needed to reach the 80% mark.
# MAGIC -- NULL handling: no delivery columns are used. Products with no category
# MAGIC --   appear as 'unknown' (filled in silver), so no revenue is dropped.
# MAGIC WITH category_revenue AS (
# MAGIC     SELECT product_category_name_english AS category,
# MAGIC            SUM(price)                    AS revenue
# MAGIC     FROM order_details
# MAGIC     WHERE order_status = 'delivered'
# MAGIC     GROUP BY product_category_name_english
# MAGIC ),
# MAGIC shares AS (
# MAGIC     SELECT category,
# MAGIC            revenue,
# MAGIC            CAST(revenue AS DOUBLE) / SUM(CAST(revenue AS DOUBLE)) OVER () AS revenue_share
# MAGIC     FROM category_revenue
# MAGIC ),
# MAGIC cumulative AS (
# MAGIC     SELECT category,
# MAGIC            revenue,
# MAGIC            revenue_share,
# MAGIC            SUM(revenue_share) OVER (
# MAGIC                ORDER BY revenue DESC, category
# MAGIC                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
# MAGIC            ) AS cumulative_share
# MAGIC     FROM shares
# MAGIC )
# MAGIC SELECT ROW_NUMBER() OVER (ORDER BY revenue DESC, category) AS revenue_rank,
# MAGIC        category,
# MAGIC        revenue,
# MAGIC        ROUND(100 * revenue_share, 2)     AS revenue_pct,
# MAGIC        ROUND(100 * cumulative_share, 2)  AS cumulative_pct,
# MAGIC        CASE WHEN cumulative_share - revenue_share < 0.8
# MAGIC             THEN 'A (top 80%)' ELSE 'B (last 20%)' END AS pareto_class
# MAGIC FROM cumulative
# MAGIC ORDER BY revenue_rank

# COMMAND ----------

# DBTITLE 1,Query 8a: UNOPTIMIZED - share of each state's revenue that arrived late
# MAGIC %sql
# MAGIC -- QUERY 8a: UNOPTIMIZED - share of each state's revenue that arrived late
# MAGIC -- Business question: For each customer state, how much of its delivered
# MAGIC --   revenue came from orders that were delivered after the promised date?
# MAGIC --   (Queries 8a and 8b return identical results.)
# MAGIC -- Why this version is slow:
# MAGIC --   * three correlated scalar subqueries, each re-reading order_details, on
# MAGIC --     top of the driver query. The outer WHERE delivered_orders > 0 also makes
# MAGIC --     Spark evaluate that subquery a second time. Result: 5 scans of
# MAGIC --     order_details, 14 aggregations, 8 shuffles and 4 joins in the plan
# MAGIC --   * the driver is SELECT DISTINCT over SELECT * of the whole wide table
# MAGIC --   * the filters live inside each subquery instead of being applied once
# MAGIC --   * COUNT(DISTINCT) in a subquery, and a final WHERE to drop states with no
# MAGIC --     matching rows, which the other version never produces
# MAGIC -- NULL handling: only delivered orders with a known is_late are counted, in
# MAGIC --   every subquery, so the numerator and denominator cover the same orders.
# MAGIC SELECT customer_state,
# MAGIC        delivered_orders,
# MAGIC        delivered_revenue,
# MAGIC        late_revenue,
# MAGIC        ROUND(100 * late_revenue / delivered_revenue, 2) AS late_revenue_pct
# MAGIC FROM (
# MAGIC     SELECT s.customer_state,
# MAGIC            (SELECT COUNT(DISTINCT x.order_id)
# MAGIC             FROM order_details x
# MAGIC             WHERE x.customer_state = s.customer_state
# MAGIC               AND x.order_status = 'delivered'
# MAGIC               AND x.is_late IS NOT NULL)                AS delivered_orders,
# MAGIC            (SELECT SUM(x.price)
# MAGIC             FROM order_details x
# MAGIC             WHERE x.customer_state = s.customer_state
# MAGIC               AND x.order_status = 'delivered'
# MAGIC               AND x.is_late IS NOT NULL)                AS delivered_revenue,
# MAGIC            (SELECT COALESCE(SUM(x.price), 0)
# MAGIC             FROM order_details x
# MAGIC             WHERE x.customer_state = s.customer_state
# MAGIC               AND x.order_status = 'delivered'
# MAGIC               AND x.is_late)                            AS late_revenue
# MAGIC     FROM (SELECT DISTINCT customer_state
# MAGIC           FROM (SELECT * FROM order_details) t) s
# MAGIC ) r
# MAGIC WHERE delivered_orders > 0
# MAGIC ORDER BY late_revenue_pct DESC, customer_state

# COMMAND ----------

# DBTITLE 1,Query 8b: OPTIMIZED - same question as 8a
# MAGIC %sql
# MAGIC -- QUERY 8b: OPTIMIZED - same question as 8a
# MAGIC -- What changed and why it is faster:
# MAGIC --   1. One scan instead of five. The three correlated subqueries become one
# MAGIC --      GROUP BY with conditional aggregation (CASE WHEN is_late), so every
# MAGIC --      number is computed in a single pass over the data. The plan shrinks to
# MAGIC --      1 scan, 4 aggregations, 3 shuffles and no joins.
# MAGIC --   2. Filter early. The WHERE clause runs once, before the aggregation, so
# MAGIC --      only delivered orders with a known outcome are ever grouped.
# MAGIC --   3. Read only the needed columns. No SELECT *. Only customer_state,
# MAGIC --      order_id, price, order_status and is_late are read. In Parquet that
# MAGIC --      means 5 of 27 columns come off disk (the wide table has 27).
# MAGIC --   4. No per-state re-execution and no DISTINCT driver query. GROUP BY already
# MAGIC --      yields one row per state.
# MAGIC --   Note: Catalyst already prunes unused columns and pushes filters down (8a
# MAGIC --   reads only 1 to 4 columns per scan too), so point 3 helps little in Spark.
# MAGIC --   The big win is points 1 and 4: Spark does not merge several correlated
# MAGIC --   subqueries into one scan for you. Run "python run_sql.py --query 8" to
# MAGIC --   see scan counts and timings (a typical speedup on this small data is about
# MAGIC --   2x and varies from run to run, the plan difference is the stable part).
# MAGIC -- NULL handling: identical to 8a. is_late IS NOT NULL keeps unknown outcomes out
# MAGIC --   of both the numerator and the denominator.
# MAGIC SELECT customer_state,
# MAGIC        COUNT(DISTINCT order_id)                                      AS delivered_orders,
# MAGIC        SUM(price)                                                    AS delivered_revenue,
# MAGIC        COALESCE(SUM(CASE WHEN is_late THEN price END), 0)            AS late_revenue,
# MAGIC        ROUND(100 * COALESCE(SUM(CASE WHEN is_late THEN price END), 0)
# MAGIC                  / SUM(price), 2)                                    AS late_revenue_pct
# MAGIC FROM order_details
# MAGIC WHERE order_status = 'delivered'
# MAGIC   AND is_late IS NOT NULL
# MAGIC GROUP BY customer_state
# MAGIC ORDER BY late_revenue_pct DESC, customer_state

# COMMAND ----------

# MAGIC %md
# MAGIC Query 8 is written two ways (an unoptimized and an optimized version). The cell below shows both physical plans,
# MAGIC times them, and checks that they return the same rows. The key number in each plan is how many times the big table is
# MAGIC scanned. Timings on a shared serverless cluster (and cached data) are noisy, so trust the plans more than the seconds.

# COMMAND ----------

# DBTITLE 1,Compare the variants of query 8
# Query 8: the same question written two ways. Compare plans, timings and results.
VARIANTS_8 = {
    "8a": """
-- QUERY 8a: UNOPTIMIZED - share of each state's revenue that arrived late
-- Business question: For each customer state, how much of its delivered
--   revenue came from orders that were delivered after the promised date?
--   (Queries 8a and 8b return identical results.)
-- Why this version is slow:
--   * three correlated scalar subqueries, each re-reading order_details, on
--     top of the driver query. The outer WHERE delivered_orders > 0 also makes
--     Spark evaluate that subquery a second time. Result: 5 scans of
--     order_details, 14 aggregations, 8 shuffles and 4 joins in the plan
--   * the driver is SELECT DISTINCT over SELECT * of the whole wide table
--   * the filters live inside each subquery instead of being applied once
--   * COUNT(DISTINCT) in a subquery, and a final WHERE to drop states with no
--     matching rows, which the other version never produces
-- NULL handling: only delivered orders with a known is_late are counted, in
--   every subquery, so the numerator and denominator cover the same orders.
SELECT customer_state,
       delivered_orders,
       delivered_revenue,
       late_revenue,
       ROUND(100 * late_revenue / delivered_revenue, 2) AS late_revenue_pct
FROM (
    SELECT s.customer_state,
           (SELECT COUNT(DISTINCT x.order_id)
            FROM order_details x
            WHERE x.customer_state = s.customer_state
              AND x.order_status = 'delivered'
              AND x.is_late IS NOT NULL)                AS delivered_orders,
           (SELECT SUM(x.price)
            FROM order_details x
            WHERE x.customer_state = s.customer_state
              AND x.order_status = 'delivered'
              AND x.is_late IS NOT NULL)                AS delivered_revenue,
           (SELECT COALESCE(SUM(x.price), 0)
            FROM order_details x
            WHERE x.customer_state = s.customer_state
              AND x.order_status = 'delivered'
              AND x.is_late)                            AS late_revenue
    FROM (SELECT DISTINCT customer_state
          FROM (SELECT * FROM order_details) t) s
) r
WHERE delivered_orders > 0
ORDER BY late_revenue_pct DESC, customer_state
""",
    "8b": """
-- QUERY 8b: OPTIMIZED - same question as 8a
-- What changed and why it is faster:
--   1. One scan instead of five. The three correlated subqueries become one
--      GROUP BY with conditional aggregation (CASE WHEN is_late), so every
--      number is computed in a single pass over the data. The plan shrinks to
--      1 scan, 4 aggregations, 3 shuffles and no joins.
--   2. Filter early. The WHERE clause runs once, before the aggregation, so
--      only delivered orders with a known outcome are ever grouped.
--   3. Read only the needed columns. No SELECT *. Only customer_state,
--      order_id, price, order_status and is_late are read. In Parquet that
--      means 5 of 27 columns come off disk (the wide table has 27).
--   4. No per-state re-execution and no DISTINCT driver query. GROUP BY already
--      yields one row per state.
--   Note: Catalyst already prunes unused columns and pushes filters down (8a
--   reads only 1 to 4 columns per scan too), so point 3 helps little in Spark.
--   The big win is points 1 and 4: Spark does not merge several correlated
--   subqueries into one scan for you. Run "python run_sql.py --query 8" to
--   see scan counts and timings (a typical speedup on this small data is about
--   2x and varies from run to run, the plan difference is the stable part).
-- NULL handling: identical to 8a. is_late IS NOT NULL keeps unknown outcomes out
--   of both the numerator and the denominator.
SELECT customer_state,
       COUNT(DISTINCT order_id)                                      AS delivered_orders,
       SUM(price)                                                    AS delivered_revenue,
       COALESCE(SUM(CASE WHEN is_late THEN price END), 0)            AS late_revenue,
       ROUND(100 * COALESCE(SUM(CASE WHEN is_late THEN price END), 0)
                 / SUM(price), 2)                                    AS late_revenue_pct
FROM order_details
WHERE order_status = 'delivered'
  AND is_late IS NOT NULL
GROUP BY customer_state
ORDER BY late_revenue_pct DESC, customer_state
"""
}
VARIANT_RESULTS_8 = {}
for _qid, _sql in VARIANTS_8.items():
    _df = spark.sql(_sql)
    print(f"----- {_qid}: physical plan -----")
    _df.explain("formatted")
    _df.collect()  # warm-up run, not timed
    _seconds = []
    for _ in range(3):
        _start = time.perf_counter()
        _rows = _df.collect()
        _seconds.append(time.perf_counter() - _start)
    VARIANT_RESULTS_8[_qid] = [tuple(r) for r in _rows]
    print(f"{_qid}: median {sorted(_seconds)[1]:.2f}s over 3 runs, {len(_rows)} rows")
_first = next(iter(VARIANT_RESULTS_8.values()))
IDENTICAL_8 = all(v == _first for v in VARIANT_RESULTS_8.values())
print("identical results across the variants:", IDENTICAL_8)
