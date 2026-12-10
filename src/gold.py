"""Gold layer: business-ready aggregates built from silver.

Revenue = sum(price) (freight is reported separately). Revenue and delivery
tables only use orders whose status is in config.GOLD_ORDER_STATUSES.
"""
import logging
from typing import List

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

import config
from src import io_utils

log = logging.getLogger(__name__)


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


def run_gold(spark: SparkSession) -> None:
    """Read silver and write the four gold deliverables."""
    log.info("=== GOLD: start ===")
    statuses = config.GOLD_ORDER_STATUSES
    details = io_utils.read_parquet(spark, config.SILVER_DIR / "order_details")
    payments = io_utils.read_parquet(spark, config.SILVER_DIR / "order_payments")
    orders = io_utils.read_parquet(spark, config.SILVER_DIR / "orders")

    outputs = {
        "sales_daily": sales_daily(details, statuses),
        "sales_monthly": sales_monthly(details, statuses),
        "delivery_delay_by_category_state": delivery_delay_by_category_state(details, statuses),
        "top_customers": top_customers(details, statuses, config.TOP_N),
        "top_sellers": top_sellers(details, statuses, config.TOP_N),
        "payment_type_mix": payment_type_mix(payments, orders, statuses),
    }
    for name, df in outputs.items():
        io_utils.write_parquet(df, config.GOLD_DIR / name, f"gold.{name}")
    log.info("=== GOLD: done ===")
