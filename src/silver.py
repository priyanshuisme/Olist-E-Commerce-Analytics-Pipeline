"""Silver layer: typed, de-duplicated, null-handled tables plus one wide join.

Each clean_* function is pure (DataFrame in, DataFrame out) so it can be unit
tested on small in-memory data.
"""
import logging
from typing import List

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

import config
from src import io_utils

log = logging.getLogger(__name__)

TS_FMT = "yyyy-MM-dd HH:mm:ss"  # timestamp format used by the Olist CSVs


# --- helpers ---------------------------------------------------------------
def _clean_strings(df: DataFrame) -> DataFrame:
    """Trim every string column and turn blank strings into NULL."""
    for field in df.schema.fields:
        if field.dataType.simpleString() == "string":
            c = F.trim(F.col(field.name))
            df = df.withColumn(field.name, F.when(c == "", None).otherwise(c))
    return df


def _dedupe(df: DataFrame, keys: List[str], name: str) -> DataFrame:
    """Drop duplicate rows on `keys` and log how many were removed."""
    before = df.count()
    out = df.dropDuplicates(keys)
    removed = before - out.count()
    log.info("silver.%-22s duplicates removed on %s: %d", name, keys, removed)
    return out


def _drop_null_keys(df: DataFrame, keys: List[str], name: str) -> DataFrame:
    """Rows without their key cannot be joined or deduped, so drop them."""
    before = df.count()
    out = df.dropna(subset=keys)
    log.info("silver.%-22s null-key rows dropped: %d", name, before - out.count())
    return out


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
    df = _drop_null_keys(df, ["order_id", "customer_id"], "orders")
    return _dedupe(df, ["order_id"], "orders")


def clean_order_items(df: DataFrame) -> DataFrame:
    df = _clean_strings(df)
    df = (
        df.withColumn("order_item_id", F.col("order_item_id").cast("int"))
        .withColumn("shipping_limit_date", F.to_timestamp("shipping_limit_date", TS_FMT))
        .withColumn("price", F.col("price").cast("double"))
        .withColumn("freight_value", F.col("freight_value").cast("double"))
    )
    df = _drop_null_keys(df, ["order_id", "order_item_id", "product_id"], "order_items")
    return _dedupe(df, ["order_id", "order_item_id"], "order_items")


def clean_customers(df: DataFrame) -> DataFrame:
    df = _clean_strings(df).withColumn("customer_state", F.upper("customer_state"))
    df = df.withColumn("customer_zip_code_prefix", F.col("customer_zip_code_prefix").cast("string"))
    df = _drop_null_keys(df, ["customer_id"], "customers")
    return _dedupe(df, ["customer_id"], "customers")


def clean_sellers(df: DataFrame) -> DataFrame:
    df = _clean_strings(df).withColumn("seller_state", F.upper("seller_state"))
    df = _drop_null_keys(df, ["seller_id"], "sellers")
    return _dedupe(df, ["seller_id"], "sellers")


def clean_category_translation(df: DataFrame) -> DataFrame:
    # The source file starts with a UTF-8 BOM that can leak into the first
    # column name, so strip it defensively.
    df = df.toDF(*[c.replace("﻿", "").strip() for c in df.columns])
    df = _clean_strings(df)
    df = _drop_null_keys(df, ["product_category_name"], "category_translation")
    return _dedupe(df, ["product_category_name"], "category_translation")


def clean_products(products: DataFrame, translation: DataFrame) -> DataFrame:
    df = _clean_strings(products)
    # Fix the misspelled source column names ("lenght").
    df = df.withColumnRenamed("product_name_lenght", "product_name_length")
    df = df.withColumnRenamed("product_description_lenght", "product_description_length")
    for c in ["product_name_length", "product_description_length", "product_photos_qty"]:
        df = df.withColumn(c, F.col(c).cast("int"))
    for c in ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]:
        df = df.withColumn(c, F.col(c).cast("double"))
    df = _drop_null_keys(df, ["product_id"], "products")
    df = _dedupe(df, ["product_id"], "products")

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
        .withColumn("payment_value", F.col("payment_value").cast("double"))
    )
    df = _drop_null_keys(df, ["order_id", "payment_sequential"], "order_payments")
    return _dedupe(df, ["order_id", "payment_sequential"], "order_payments")


def clean_order_reviews(df: DataFrame) -> DataFrame:
    df = _clean_strings(df)
    df = (
        df.withColumn("review_score", F.col("review_score").cast("int"))
        .withColumn("review_creation_date", F.to_timestamp("review_creation_date", TS_FMT))
        .withColumn("review_answer_timestamp", F.to_timestamp("review_answer_timestamp", TS_FMT))
    )
    df = _drop_null_keys(df, ["review_id", "order_id"], "order_reviews")
    # review_id repeats across orders in the source, so the key is the pair.
    return _dedupe(df, ["review_id", "order_id"], "order_reviews")


def clean_geolocation(df: DataFrame) -> DataFrame:
    df = _clean_strings(df)
    df = df.withColumn("geolocation_lat", F.col("geolocation_lat").cast("double")).withColumn(
        "geolocation_lng", F.col("geolocation_lng").cast("double")
    )
    df = _drop_null_keys(df, ["geolocation_zip_code_prefix"], "geolocation")
    # ~1M rows with many points per zip prefix -> one centroid row per prefix.
    out = df.groupBy("geolocation_zip_code_prefix").agg(
        F.avg("geolocation_lat").alias("geolocation_lat"),
        F.avg("geolocation_lng").alias("geolocation_lng"),
        F.min("geolocation_city").alias("geolocation_city"),
        F.min(F.upper("geolocation_state")).alias("geolocation_state"),
    )
    log.info("silver.%-22s collapsed %d rows to %d zip prefixes", "geolocation", df.count(), out.count())
    return out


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
    # Delivery metrics (NULL for orders that were never delivered).
    delivered = F.col("order_delivered_customer_date")
    df = (
        df.withColumn("delivery_days", F.datediff(delivered, F.col("order_purchase_timestamp")))
        .withColumn("delivery_delay_days", F.datediff(delivered, F.col("order_estimated_delivery_date")))
        .withColumn("is_late", F.when(delivered.isNull(), None).otherwise(F.col("delivery_delay_days") > 0))
    )
    return df


# --- orchestration ---------------------------------------------------------
def run_silver(spark: SparkSession) -> None:
    """Read bronze, clean every table, write silver, then build order_details."""
    log.info("=== SILVER: start ===")

    def bronze(name: str) -> DataFrame:
        return io_utils.read_parquet(spark, config.BRONZE_DIR / name)

    def save(df: DataFrame, name: str) -> DataFrame:
        io_utils.write_parquet(df, config.SILVER_DIR / name, f"silver.{name}")
        # Re-read so downstream steps use the persisted data, not the full plan.
        return io_utils.read_parquet(spark, config.SILVER_DIR / name)

    orders = save(clean_orders(bronze("orders")), "orders")
    items = save(clean_order_items(bronze("order_items")), "order_items")
    customers = save(clean_customers(bronze("customers")), "customers")
    save(clean_sellers(bronze("sellers")), "sellers")
    translation = clean_category_translation(bronze("category_translation"))
    products = save(clean_products(bronze("products"), translation), "products")
    payments = save(clean_order_payments(bronze("order_payments")), "order_payments")
    save(clean_order_reviews(bronze("order_reviews")), "order_reviews")
    save(clean_geolocation(bronze("geolocation")), "geolocation")

    details = build_order_details(orders, items, customers, products, payments)
    save(details, "order_details")
    log.info("=== SILVER: done ===")
