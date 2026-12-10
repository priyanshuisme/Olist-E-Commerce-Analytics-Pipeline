from datetime import datetime

from src import silver


def test_clean_orders_casts_dates_and_dedupes(spark):
    df = spark.createDataFrame(
        [
            ("o1", "c1", "delivered", "2018-01-01 10:00:00", None, None, "2018-01-05 10:00:00", "2018-01-10 00:00:00"),
            ("o1", "c1", "delivered", "2018-01-01 10:00:00", None, None, "2018-01-05 10:00:00", "2018-01-10 00:00:00"),
            ("o2", "c2", "canceled", "2018-02-01 08:30:00", None, None, None, "2018-02-10 00:00:00"),
        ],
        "order_id string, customer_id string, order_status string, order_purchase_timestamp string,"
        " order_approved_at string, order_delivered_carrier_date string,"
        " order_delivered_customer_date string, order_estimated_delivery_date string",
    )
    out = silver.clean_orders(df)
    assert out.count() == 2  # duplicate o1 removed
    row = out.filter("order_id = 'o1'").first()
    assert row.order_purchase_timestamp == datetime(2018, 1, 1, 10, 0, 0)
    # An undelivered order keeps a NULL delivery date.
    assert out.filter("order_id = 'o2'").first().order_delivered_customer_date is None


def test_clean_products_category_fallback_and_rename(spark):
    products = spark.createDataFrame(
        [("p1", "beleza_saude", "40", "300", "2", "500", "10", "5", "8"),
         ("p2", None, "10", "20", "1", "100", "1", "1", "1"),
         ("p3", "pc_gamer", "10", "20", "1", "100", "1", "1", "1")],
        "product_id string, product_category_name string, product_name_lenght string,"
        " product_description_lenght string, product_photos_qty string, product_weight_g string,"
        " product_length_cm string, product_height_cm string, product_width_cm string",
    )
    translation = spark.createDataFrame(
        [("beleza_saude", "health_beauty")],
        "product_category_name string, product_category_name_english string",
    )
    out = {r.product_id: r for r in silver.clean_products(products, translation).collect()}
    assert out["p1"].product_category_name_english == "health_beauty"  # translated
    assert out["p2"].product_category_name_english == "unknown"  # null category
    assert out["p3"].product_category_name_english == "pc_gamer"  # not in translation -> PT name
    assert "product_name_length" in silver.clean_products(products, translation).columns


def test_payments_do_not_inflate_item_revenue(spark):
    """Two items + two payments must still sum to the item revenue, not 2x."""
    orders = spark.createDataFrame(
        [("o1", "c1", "delivered", datetime(2018, 1, 1), datetime(2018, 1, 5), datetime(2018, 1, 10))],
        "order_id string, customer_id string, order_status string, order_purchase_timestamp timestamp,"
        " order_delivered_customer_date timestamp, order_estimated_delivery_date timestamp",
    )
    items = spark.createDataFrame(
        [("o1", 1, "p1", "s1", 10.0, 1.0), ("o1", 2, "p1", "s1", 20.0, 2.0)],
        "order_id string, order_item_id int, product_id string, seller_id string, price double, freight_value double",
    )
    customers = spark.createDataFrame(
        [("c1", "u1", "sp", "SP")],
        "customer_id string, customer_unique_id string, customer_city string, customer_state string",
    )
    products = spark.createDataFrame(
        [("p1", "cat", "cat_en", 100.0)],
        "product_id string, product_category_name string, product_category_name_english string, product_weight_g double",
    )
    payments = spark.createDataFrame(
        [("o1", 1, "credit_card", 1, 20.0), ("o1", 2, "voucher", 1, 13.0)],
        "order_id string, payment_sequential int, payment_type string, payment_installments int, payment_value double",
    )
    out = silver.build_order_details(orders, items, customers, products, payments)
    assert out.count() == 2
    assert out.agg({"price": "sum"}).first()[0] == 30.0
    row = out.first()
    assert row.main_payment_type == "credit_card"
    assert row.order_payment_value == 33.0
    assert row.delivery_days == 4 and row.delivery_delay_days == -5 and row.is_late is False
