"""Silver layer transformations: typed, de-duplicated, null-handled tables plus
one wide join.

Everything here is pure: DataFrames in, DataFrames out. No file I/O, no config,
no logging and no Spark actions, so the module can be imported into a
Databricks notebook as is. Reading/writing lives in src/io_utils.py and the
wiring in src/pipeline.py.
"""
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
