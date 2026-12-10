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

## Data quality
Checks run automatically after each layer (`src/dq.py`; rules live in `config.py`). Every check writes one row
(`run_id, run_timestamp, layer, table, check_name, expected, actual, status, details`) appended to
`data/audit/dq_results`, so runs build up history. A PASS/FAIL summary prints at the end of every run.

```bash
.venv/bin/python main.py --fail-on-dq   # exit code 2 if any check FAILs (1 = pipeline error)
```

| Check | Layers |
|-------|--------|
| Record counts: CSV vs bronze (independent `csv` parser), bronze vs silver (expected count derived from bronze: NULL keys and duplicates removed; geolocation collapse explained), silver vs gold | all |
| NULLs on key columns, duplicates on primary keys | all |
| Schema (column names and types) vs `EXPECTED_SCHEMAS` | all |
| Freshness of `order_purchase_timestamp` (`FRESHNESS_MAX_AGE_DAYS`, measured against `FRESHNESS_REFERENCE_DATE`) | silver |
| Revenue reconciliation: silver delivered `sum(price)` = gold daily = gold monthly (exact decimals) | gold |
| Referential integrity (`REFERENTIAL_RULES`: items→orders/products/sellers, orders→customers, ...) | silver |

`src/dq.py` is pure like the transformations: it takes DataFrames and returns result rows. Reading, the audit
append and logging are in `io_utils.py` / `pipeline.py`. The freshness reference date is pinned to the end of the
Olist export (2018-10-31) because the data is a static snapshot; set it to `None` to measure against today.
Set `OLIST_DATA_DIR` to run the pipeline against another data folder (useful for testing failures on a copy).

## Design notes
- **Revenue** is `sum(price)`; freight is reported separately. Revenue and delivery tables use only `delivered` orders (`GOLD_ORDER_STATUSES` in `config.py`).
- **Payments are aggregated per order before joining.** Joining raw payment rows onto order items repeats each item once per payment and inflates revenue. The `order_payment_*` columns in `order_details` repeat on every item of an order, so never sum them across rows.
- **Orders with no items** are dropped from `order_details` (they are not sales). Items whose product is missing keep the row with category `unknown`.
- **Categories** missing from the translation file fall back to their Portuguese name; a NULL category becomes `unknown`.
- **Geolocation** is collapsed to one centroid row per zip prefix. It is written to silver but not joined into `order_details`.
- **Money** (`price`, `freight_value`, `payment_value`) is `decimal(10,2)`, so sums are exact. Gold sums widen to `decimal(21,2)`.
- **Delivery metrics are NULL, not 0/false, when an order has no delivered date**: `delivery_days`, `delivery_delay_days` and `is_late` are only set for orders that arrived. A genuine on-time delivery is `0` / `false`, which stays distinct from "not delivered".

## Code structure
`src/silver.py` and `src/gold.py` are **pure** (DataFrame in, DataFrame out; no file I/O, config or logging), so they can be imported into a Databricks notebook unchanged:

```python
from src import silver, gold
silver_tables = silver.build_silver({"orders": ..., "order_items": ..., ...})  # dict of DataFrames
gold_tables = gold.build_gold(silver_tables, ["delivered"], top_n=100)
```

All reading and writing is in `src/io_utils.py`; `src/pipeline.py` wires I/O to the transformations.

```
main.py  config.py  requirements.txt
src/   spark_session.py  logging_setup.py  io_utils.py  pipeline.py  silver.py  gold.py
tests/ conftest.py  test_silver.py  test_gold.py
```
