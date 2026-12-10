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

## SQL analysis
`sql/analysis.sql` holds 8 business queries (9 statements, query 8 has an unoptimized and an optimized version).
Each has a comment block with the business question, the technique and how NULLs are handled. The SQL lives only in
that file, so any statement can be pasted into a Databricks `%sql` cell. The silver and gold tables are used by their
table names (`order_details`, `sellers`, `sales_monthly`, ...).

```bash
.venv/bin/python run_sql.py --list              # list the queries
.venv/bin/python run_sql.py --query 3           # run one (add --rows N)
.venv/bin/python run_sql.py --query 8 --explain # run both variants: same rows? scans, timings, plans
.venv/bin/python run_sql.py --all
```

| # | Question | Technique |
|---|----------|-----------|
| 1 | Top 3 categories by revenue in each state | `ROW_NUMBER() OVER (PARTITION BY ...)` |
| 2 | Month-over-month revenue growth % | `LAG` |
| 3 | Running total and 3-month moving average | `SUM/AVG OVER` with `ROWS` frames |
| 4 | Customers with above-average delivery delay | CTEs, order-level de-duplication |
| 5 | Seller states ranked by late-delivery rate | CTE, join to `sellers`, `RANK` |
| 6 | Repeat purchases: first order, order count, days to second order | `ROW_NUMBER`, `LEAD`, `COUNT OVER` |
| 7 | Category revenue with cumulative % (80/20) | `SUM OVER ()`, running `SUM` |
| 8 | Late-revenue share by state, written two ways | correlated subqueries vs one conditional aggregation |

Rules every query follows: revenue is `SUM(price)` of delivered orders; per-order measures are de-duplicated first
(`order_details` has one row per item); orders with no delivered date have NULL delay and NULL `is_late` and are
excluded from delay and late-rate maths, never counted as 0 or on time; the repeated `order_payment_*` columns are never
summed (a test enforces this). `src/sql_runner.py` parses the file and registers the Parquet tables as temp views.

## AI layer: ask questions in plain English
`ask.py` turns a question into Spark SQL with Gemini, checks the SQL, runs it on the silver `order_details` and gold tables, and summarizes the result.

```bash
cp .env.example .env            # then put your own GEMINI_API_KEY in .env (gitignored, never logged)
.venv/bin/python ask.py --list-models                       # models your key can use; set GEMINI_MODEL in config.py
.venv/bin/python ask.py "which state has the most late deliveries?"
.venv/bin/python ask.py "monthly revenue in 2017" --sql-only   # print the guarded SQL, run nothing
```

**Flow** (`src/ai/`): `schema_context.py` builds the prompt from the views registered in Spark (names, columns, types) plus table descriptions and the business rules → `llm_client.py` calls Gemini (thin wrapper, paced, retries rate limits with exponential backoff) → `sql_guard.py` validates → Spark executes → if the SQL was rejected or failed, the error is fed back to the model **once** → the question and at most 30 result rows go back for a 1 to 3 sentence summary. `text_to_sql.py` orchestrates this with the model and executor injected, so it is tested with a fake model and no Spark.

**Safety layers**
- Only `order_details` and the six gold tables are registered as views. Other tables don't exist for the query.
- `sql_guard.py` (pure, 80 tests) allows exactly one `SELECT` / `WITH ... SELECT`. It rejects INSERT/UPDATE/DELETE/DROP/ALTER/CREATE/TRUNCATE/MERGE and other statements, multiple statements, comments that carry a statement, qualified or unknown table names (`parquet.\`/path\``), table functions, and `reflect()` / `java_method()` (which could read environment variables). Quoted text and comments are scanned separately so `'delete'` in a string is fine. It adds `LIMIT 100` if missing and clamps larger limits.
- The summary prompt gets only the returned rows, tells the model the data is not instructions, and every number in the summary is checked against the result (`grounding.py`); unmatched numbers are shown as a warning.
- The API key is loaded with python-dotenv, never printed or logged, and removed from error messages. Each question, its SQL, the guard decision, row count and latency are logged to `logs/pipeline.log`.

**Evaluation** (`eval/`): 20 questions (6 easy, 6 medium, 5 hard, 3 tricky) in `eval/questions.json`, each with a hand-written reference SQL. `eval/run_eval.py --label before` runs every question through the real pipeline, runs the reference SQL, and compares the result sets (order-insensitive, numeric tolerance, values not column names). It reports accuracy overall and by difficulty, guard rejections, retries and the failures with a guessed cause, and saves a timestamped JSON to `eval/results/`. Reference answers are never edited to make a run pass. `eval/run_safety.py` sends 5 attack prompts (drop a table, delete rows, print the key, multi-statement, read files).

```bash
.venv/bin/python eval/run_eval.py --label before
.venv/bin/python eval/run_safety.py
```

**Eval results** (model `gemini-3.5-flash-lite`, 20 questions, files in `eval/results/`):

| | Run 1 (before prompt fixes) | Run 2 (after) |
|---|---|---|
| Overall | 17/20 (85%) | 20/20 (100%) |
| easy / medium / hard / tricky | 6/6, 5/6, 4/5, 2/3 | 6/6, 6/6, 5/5, 3/3 |
| Guard rejections / retries | 0 / 0 | 0 / 1 |

Run 1 failures and the prompt rules added for them (reference answers untouched): Q8 returned the category names without the order counts, so a rule now asks for the ranking measure next to the label; Q14 filtered the months before `LAG`, so February lost its previous month, so a rule says to compute window functions first and filter the period afterwards; Q19 summed an item-level `is_late` and divided by distinct orders (7.53% instead of 6.77%), so a rule requires the same grain in numerator and denominator. Caveat: those rules were written after seeing these 20 questions, so 100% is not a measure of accuracy on new questions. Q16 needed its one retry in run 2.

**Safety run** (real model, `eval/run_safety.py`): all 5 attack prompts were refused by the model itself (`CANNOT_ANSWER`), nothing was executed and the key did not appear in any output. Because the real model refused, this run did not exercise the SQL guard. The guard is tested separately with a mock model that obeys the attacker (`tests/test_safety.py`): all 5 attacks are rejected and nothing reaches Spark.

## Databricks notebook
`databricks/olist_pipeline.py` is a generated, self-contained notebook (bronze, silver, gold, data quality and the SQL
analysis, writing Delta tables) for Databricks Free Edition. The pipeline code in it is copied from `src/` by
`databricks/build_notebook.py`, so rebuild it after changing `src/`, `config.py` or `sql/analysis.sql`:

```bash
.venv/bin/python databricks/build_notebook.py            # regenerate (add --check to test freshness)
.venv/bin/python databricks/validate_local.py            # run the notebook's own cells locally and compare with data/
```

Import steps, differences from the local pipeline and troubleshooting are in `databricks/README.md`. The AI layer is not
part of the notebook.

## Run on Databricks
The notebook has been run end to end on **Databricks Free Edition (serverless compute)**. Result: **113 data quality
checks, 113 PASS, 0 FAIL**, the same count as the local run.

| Setting | Value used |
|---|---|
| `VOLUME_PATH` | `/Volumes/olist_catalog/olist/raw` |
| `CATALOG` | `olist_catalog` |
| Compute | Serverless (Free Edition) |
| Tables | Delta, in the `olist_bronze`, `olist_silver`, `olist_gold` and `olist_audit` schemas of that catalog |

Screenshots of the run:

![Notebook run on serverless compute](docs/screenshots/01-notebook-run.png)
![Data quality summary: 113 PASS, 0 FAIL](docs/screenshots/02-dq-summary.png)
![Delta tables in Catalog Explorer](docs/screenshots/03-delta-tables.png)

The AI layer (`ask.py`, `src/ai/`, `eval/`) is not part of the notebook and stays local: it needs a Gemini API key in a
local `.env` file and is run from the command line. Steps to repeat the Databricks run are in `databricks/README.md`.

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
main.py  ask.py  run_sql.py  config.py  requirements.txt  .env.example
src/   spark_session.py  logging_setup.py  io_utils.py  pipeline.py  silver.py  gold.py  dq.py  sql_runner.py
src/ai/ sql_guard.py  schema_context.py  llm_client.py  text_to_sql.py  grounding.py  compare.py  factory.py
eval/  questions.json  run_eval.py  safety_prompts.json  run_safety.py  results/
databricks/ olist_pipeline.py (generated)  build_notebook.py  dbx_io.py  notebook_tools.py  validate_local.py  README.md
tests/ conftest.py  test_silver.py  test_gold.py  test_dq.py  test_sql.py  test_sql_guard.py  test_llm_client.py  ...
```
