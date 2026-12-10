# Olist PySpark Pipeline

Local medallion pipeline (bronze → silver → gold) for the
[Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

## Setup

Requires Java 17 and Python 3.12.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Put the 9 Olist CSVs in `data/raw/` (the `data/` folder is gitignored).

## Run

```bash
.venv/bin/python main.py                  # bronze -> silver -> gold (~80 s)
.venv/bin/python main.py --layer silver   # a single layer (needs the previous layer's output)
.venv/bin/pytest                          # unit tests
```

Logs go to the console and `logs/pipeline.log`.

## Layers

| Layer  | What it does | Output |
|--------|--------------|--------|
| Bronze | Reads each CSV with every column as string and writes Parquet, unchanged | `data/bronze/<table>/` |
| Silver | Casts types and dates, trims text, drops null-key rows and duplicates, translates product categories to English, joins orders + items + customers + products + payments | `data/silver/<table>/`, `data/silver/order_details/` |
| Gold   | Business aggregates (below) | `data/gold/<table>/` |

### Gold tables
- `sales_daily`, `sales_monthly`: orders, items, revenue, freight, average order value
- `delivery_delay_by_category_state`: average delivery days, average delay, % late
- `top_customers`, `top_sellers`: top 100 by revenue (customers keyed on `customer_unique_id`)
- `payment_type_mix`: payments and value by type, with % shares

## Design notes
- **Revenue** is `sum(price)`; freight is reported separately. Revenue and delivery tables use only `delivered` orders (`GOLD_ORDER_STATUSES` in `config.py`).
- **Payments are aggregated per order before joining.** Joining raw payment rows onto order items repeats each item once per payment and inflates revenue. The `order_payment_*` columns in `order_details` repeat on every item of an order, so never sum them across rows.
- **Orders with no items** are dropped from `order_details` (they are not sales). Items whose product is missing keep the row with category `unknown`.
- **Categories** missing from the translation file fall back to their Portuguese name; a NULL category becomes `unknown`.
- **Geolocation** is collapsed to one centroid row per zip prefix. It is written to silver but not joined into `order_details`.
- Money columns are `double`; switch to `decimal` if you need exact cents.

## Layout
```
main.py  config.py  requirements.txt
src/   spark_session.py  logging_setup.py  io_utils.py  bronze.py  silver.py  gold.py
tests/ conftest.py  test_silver.py  test_gold.py
```
