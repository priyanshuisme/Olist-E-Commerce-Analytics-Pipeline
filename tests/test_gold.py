from datetime import datetime
from decimal import Decimal as D

from src import gold

SCHEMA = (
    "order_id string, order_status string, order_purchase_timestamp timestamp, price decimal(10,2),"
    " freight_value decimal(10,2), customer_unique_id string, seller_id string, customer_state string,"
    " product_category_name_english string, delivery_days int, delivery_delay_days int, is_late boolean"
)


def _details(spark):
    return spark.createDataFrame(
        [
            ("o1", "delivered", datetime(2018, 1, 1), D("10.00"), D("1.00"), "u1", "s1", "SP", "toys", 5, -2, False),
            ("o1", "delivered", datetime(2018, 1, 1), D("20.00"), D("2.00"), "u1", "s1", "SP", "toys", 5, -2, False),
            ("o2", "delivered", datetime(2018, 1, 2), D("50.00"), D("5.00"), "u2", "s2", "RJ", "toys", 12, 3, True),
            ("o3", "canceled", datetime(2018, 1, 2), D("99.00"), D("9.00"), "u3", "s2", "RJ", "toys", None, None, None),
        ],
        SCHEMA,
    )


def test_sales_monthly_excludes_non_delivered(spark):
    out = gold.sales_monthly(_details(spark), ["delivered"])
    row = out.first()
    assert row.order_month == "2018-01"
    assert row.orders == 2 and row.items_sold == 3
    assert row.revenue == D("80.00")  # the 99.00 cancelled order is excluded
    assert row.avg_order_value == D("40.00")
    assert dict(out.dtypes)["revenue"].startswith("decimal")  # money stays exact


def test_delivery_delay_counts_each_order_once(spark):
    rows = {r.customer_state: r for r in gold.delivery_delay_by_category_state(_details(spark), ["delivered"]).collect()}
    assert rows["SP"].orders == 1  # o1 has two items but is one order
    assert rows["RJ"].pct_late == 100.0


def test_top_customers_ranked_by_revenue(spark):
    rows = gold.top_customers(_details(spark), ["delivered"], 10).orderBy("rank").collect()
    assert [r.customer_unique_id for r in rows] == ["u2", "u1"]  # 50 > 30
    assert rows[0].rank == 1


def test_payment_mix_percentages_sum_to_100(spark):
    payments = spark.createDataFrame(
        [("o1", "credit_card", D("60.00")), ("o1", "voucher", D("40.00")),
         ("o2", "boleto", D("100.00")), ("o3", "boleto", D("500.00"))],
        "order_id string, payment_type string, payment_value decimal(10,2)",
    )
    orders = spark.createDataFrame(
        [("o1", "delivered"), ("o2", "delivered"), ("o3", "canceled")],
        "order_id string, order_status string",
    )
    out = gold.payment_type_mix(payments, orders, ["delivered"])
    assert abs(out.agg({"pct_of_value": "sum"}).first()[0] - 100) < D("0.05")
    assert out.count() == 3  # o3's cancelled boleto is excluded but boleto still appears via o2


def test_build_gold_returns_all_tables(spark):
    orders = spark.createDataFrame(
        [("o1", "delivered"), ("o2", "delivered")], "order_id string, order_status string"
    )
    payments = spark.createDataFrame(
        [("o1", "boleto", D("30.00")), ("o2", "voucher", D("50.00"))],
        "order_id string, payment_type string, payment_value decimal(10,2)",
    )
    out = gold.build_gold(
        {"order_details": _details(spark), "order_payments": payments, "orders": orders}, ["delivered"], 5
    )
    assert set(out) == {"sales_daily", "sales_monthly", "delivery_delay_by_category_state",
                        "top_customers", "top_sellers", "payment_type_mix"}
