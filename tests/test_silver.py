from datetime import datetime
from decimal import Decimal as D

from src import gold, silver


def test_transform_modules_are_pure():
    """silver/gold must not depend on I/O or config so they run in a notebook."""
    for mod in (silver, gold):
        assert not hasattr(mod, "io_utils")
        assert not hasattr(mod, "config")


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


def test_money_columns_are_decimal_10_2(spark):
    items = spark.createDataFrame(
        [("o1", "1", "p1", "s1", "2018-01-01 00:00:00", "29.99", "8.72")],
        "order_id string, order_item_id string, product_id string, seller_id string,"
        " shipping_limit_date string, price string, freight_value string",
    )
    payments = spark.createDataFrame(
        [("o1", "1", "credit_card", "1", "38.71")],
        "order_id string, payment_sequential string, payment_type string,"
        " payment_installments string, payment_value string",
    )
    i = silver.clean_order_items(items)
    p = silver.clean_order_payments(payments)
    assert dict(i.dtypes)["price"] == "decimal(10,2)"
    assert dict(i.dtypes)["freight_value"] == "decimal(10,2)"
    assert dict(p.dtypes)["payment_value"] == "decimal(10,2)"
    assert i.first().price == D("29.99")  # exact, no float drift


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
    result = silver.clean_products(products, translation)
    out = {r.product_id: r for r in result.collect()}
    assert out["p1"].product_category_name_english == "health_beauty"  # translated
    assert out["p2"].product_category_name_english == "unknown"  # null category
    assert out["p3"].product_category_name_english == "pc_gamer"  # not in translation -> PT name
    assert "product_name_length" in result.columns


def _details_inputs(spark, delivered):
    """Tiny fixture: one order, two items, two payments."""
    orders = spark.createDataFrame(
        [("o1", "c1", "delivered", datetime(2018, 1, 1), delivered, datetime(2018, 1, 10))],
        "order_id string, customer_id string, order_status string, order_purchase_timestamp timestamp,"
        " order_delivered_customer_date timestamp, order_estimated_delivery_date timestamp",
    )
    items = spark.createDataFrame(
        [("o1", 1, "p1", "s1", D("10.00"), D("1.00")), ("o1", 2, "p1", "s1", D("20.00"), D("2.00"))],
        "order_id string, order_item_id int, product_id string, seller_id string,"
        " price decimal(10,2), freight_value decimal(10,2)",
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
        [("o1", 1, "credit_card", 1, D("20.00")), ("o1", 2, "voucher", 1, D("13.00"))],
        "order_id string, payment_sequential int, payment_type string, payment_installments int,"
        " payment_value decimal(10,2)",
    )
    return orders, items, customers, products, payments


def test_payments_do_not_inflate_item_revenue(spark):
    """Two items + two payments must still sum to the item revenue, not 2x."""
    out = silver.build_order_details(*_details_inputs(spark, datetime(2018, 1, 5)))
    assert out.count() == 2
    assert out.agg({"price": "sum"}).first()[0] == D("30.00")
    row = out.first()
    assert row.main_payment_type == "credit_card"
    assert row.order_payment_value == D("33.00")
    assert row.delivery_days == 4 and row.delivery_delay_days == -5 and row.is_late is False


def test_undelivered_order_has_null_delivery_metrics(spark):
    """No delivered date -> days, delay and is_late are NULL, not 0 / false."""
    out = silver.build_order_details(*_details_inputs(spark, None))
    for row in out.collect():
        assert row.delivery_days is None
        assert row.delivery_delay_days is None
        assert row.is_late is None


def test_delivered_exactly_on_estimate_is_zero_delay_not_late(spark):
    """A real zero delay stays 0 / false, distinct from the NULL case."""
    out = silver.build_order_details(*_details_inputs(spark, datetime(2018, 1, 10)))
    row = out.first()
    assert row.delivery_delay_days == 0 and row.is_late is False


def test_build_silver_returns_all_tables(spark):
    """build_silver runs on in-memory frames (no I/O) and yields order_details."""
    s = lambda ddl, rows: spark.createDataFrame(rows, ddl)
    bronze = {
        "orders": s("order_id string, customer_id string, order_status string, order_purchase_timestamp string,"
                    " order_approved_at string, order_delivered_carrier_date string,"
                    " order_delivered_customer_date string, order_estimated_delivery_date string",
                    [("o1", "c1", "delivered", "2018-01-01 10:00:00", None, None, "2018-01-05 10:00:00", "2018-01-10 00:00:00")]),
        "order_items": s("order_id string, order_item_id string, product_id string, seller_id string,"
                         " shipping_limit_date string, price string, freight_value string",
                         [("o1", "1", "p1", "s1", "2018-01-03 00:00:00", "10.50", "1.25")]),
        "customers": s("customer_id string, customer_unique_id string, customer_zip_code_prefix string,"
                       " customer_city string, customer_state string", [("c1", "u1", "01000", "sp", "sp")]),
        "sellers": s("seller_id string, seller_zip_code_prefix string, seller_city string, seller_state string",
                     [("s1", "01000", "sp", "sp")]),
        "products": s("product_id string, product_category_name string, product_name_lenght string,"
                      " product_description_lenght string, product_photos_qty string, product_weight_g string,"
                      " product_length_cm string, product_height_cm string, product_width_cm string",
                      [("p1", "beleza_saude", "1", "1", "1", "1", "1", "1", "1")]),
        "category_translation": s("product_category_name string, product_category_name_english string",
                                  [("beleza_saude", "health_beauty")]),
        "order_payments": s("order_id string, payment_sequential string, payment_type string,"
                            " payment_installments string, payment_value string",
                            [("o1", "1", "boleto", "1", "11.75")]),
        "order_reviews": s("review_id string, order_id string, review_score string, review_comment_title string,"
                           " review_comment_message string, review_creation_date string, review_answer_timestamp string",
                           [("r1", "o1", "5", None, None, "2018-01-06 00:00:00", "2018-01-07 00:00:00")]),
        "geolocation": s("geolocation_zip_code_prefix string, geolocation_lat string, geolocation_lng string,"
                         " geolocation_city string, geolocation_state string",
                         [("01000", "-23.5", "-46.6", "sao paulo", "sp"), ("01000", "-23.7", "-46.8", "sao paulo", "sp")]),
    }
    out = silver.build_silver(bronze)
    assert set(out) == {"orders", "order_items", "customers", "sellers", "products",
                        "order_payments", "order_reviews", "geolocation", "order_details"}
    assert out["geolocation"].count() == 1  # collapsed to one row per zip prefix
    assert out["order_details"].first().product_category_name_english == "health_beauty"
