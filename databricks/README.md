# Running the pipeline on Databricks Free Edition

`olist_pipeline.py` is one self-contained notebook (bronze → silver → gold → data quality → SQL analysis) that runs on
**serverless** compute and stores everything as **Delta tables**. The AI layer is not included (it stays local).

## How the notebook is built (and why a single file)

| File | Role |
|---|---|
| `olist_pipeline.py` | **Generated.** Import this into Databricks. Do not edit it by hand. |
| `build_notebook.py` | Assembles the notebook from `src/silver.py`, `src/gold.py`, `src/dq.py`, the constants in `config.py`, and `sql/analysis.sql`. `--check` fails if the committed notebook is stale. |
| `dbx_io.py` | The only Databricks-specific code: table names and Delta writes instead of file paths and Parquet. |
| `notebook_tools.py`, `validate_local.py` | Static checks, and a runner that executes the notebook on your laptop. |

**Why one generated notebook instead of uploading `src/` as workspace files?** On Free Edition there is only serverless
compute and no cluster-level library or init-script setup. A single imported file has no `sys.path` step, no second
upload to forget, and no stale copy of `src/` next to a newer notebook, so *Run all* just works. The drift risk of a
copy is removed by generating it: the pipeline code is copied verbatim from `src/`, and a test rebuilds the notebook
and fails if the committed file differs.

After you change anything in `src/`, `config.py` or `sql/analysis.sql`:

```bash
python databricks/build_notebook.py
```

then re-import the notebook (step 3 below, choose to replace the old one).

## Steps

1. **Create a Volume and upload the CSVs.**
   In Databricks open **Catalog** → `workspace` → `default` → **Create** → **Volume** (managed), named `olist_raw`.
   Open the volume and use **Upload to this volume** to add the 9 CSVs from `data/raw` (keep the original file names,
   including `product_category_name_translation.csv`). Use the volume's copy-path button to get its path, for example
   `/Volumes/workspace/default/olist_raw`.
2. **Import the notebook.**
   **Workspace** → your user folder → the **⋮** menu → **Import** → *File*, and pick `databricks/olist_pipeline.py`.
   It must open as a notebook with 31 cells. (Menu names may differ slightly between releases.)
3. **Attach compute.** Choose **Serverless** in the compute selector at the top right.
4. **Edit the Config cell** (the first code cell): set `VOLUME_PATH` to your volume path. Change `CATALOG` only if your
   catalog is not `workspace`.
5. **Run all.** The pipeline creates four schemas (`olist_bronze`, `olist_silver`, `olist_gold`, `olist_audit`) and the
   Delta tables in them. I have not timed it on Databricks. Locally it takes about 2.5 minutes.
6. **Check the result.** The data quality summary cell should end with `TOTAL 113 PASS 0 FAIL -> PASS`. The tables
   should have the same row counts as the local run:

   | Table | Rows | | Table | Rows |
   |---|---|---|---|---|
   | `olist_bronze.orders` | 99,441 | | `olist_silver.order_details` | 112,650 |
   | `olist_bronze.order_items` | 112,650 | | `olist_gold.sales_daily` | 612 |
   | `olist_bronze.order_reviews` | 99,224 | | `olist_gold.sales_monthly` | 23 |
   | `olist_silver.geolocation` | 19,015 | | `olist_gold.payment_type_mix` | 4 |

   Total delivered revenue is **13,221,498.11** in silver, gold monthly and gold daily.
   The nine `%sql` cells at the bottom hold the analysis queries (query 8 has an extra cell comparing its two versions).

Re-running is safe: bronze, silver and gold are overwritten, and the audit table `olist_audit.dq_results` is appended to,
so every run adds its checks with a new `run_id`. Set `FAIL_ON_DQ = True` in the Config cell to make a failed check stop
the notebook with an error.

## What differs from the local pipeline

| Local | Databricks notebook |
|---|---|
| `get_spark()` builds a session | the provided `spark` is used, no session is created |
| paths such as `data/silver/orders` | table names `workspace.olist_silver.orders` |
| Parquet | Delta (`TABLE_FORMAT`) |
| `data/raw` on disk | CSVs in a Unity Catalog Volume (`VOLUME_PATH`) |
| logging module and `logs/` file | `print` with timestamps; no local files are written |
| Spark settings in `get_spark()` | only `spark.sql.session.timeZone=UTC` and `spark.sql.ansi.enabled=false`, the two serverless allows |
| `sql_runner.py` registers Parquet as views | one cell registers the Delta tables as temporary views, so the SQL is unchanged |

Serverless runs in ANSI mode by default, where a bad cast or a divide by zero raises an error instead of giving NULL. The
notebook switches ANSI off to match the local behaviour. No RDD, `SparkContext`, `cache()` or local-disk APIs are used,
and a test fails if one is added.

## What was checked where

Checked on a laptop (no Databricks needed): the file parses in Databricks source format, every name it uses is defined,
no serverless-incompatible calls, the code and SQL are byte-for-byte from the sources, and the notebook's own cells run
end to end on real data with Parquet instead of Delta (113 checks pass, all 15 silver and gold tables have the same row
counts as the local pipeline, revenue reconciles, all SQL cells execute). Run it yourself with
`python databricks/validate_local.py` and `pytest tests/test_databricks_notebook.py`.

**Checked on Databricks:** the notebook was run end to end on Free Edition serverless compute (catalog `olist_catalog`,
volume path `/Volumes/olist_catalog/olist/raw`) and finished with 113 data quality checks, 113 PASS and 0 FAIL. That
covers the import, Delta writes, `CREATE SCHEMA`, reading from a Volume and the two Spark settings. Runtimes were not
recorded here. If a later change breaks something, those are the first things to look at.

## Troubleshooting

| Error or symptom | Likely cause and fix |
|---|---|
| `FileNotFoundError: Missing in /Volumes/...` | Wrong `VOLUME_PATH`, or a file was not uploaded or was renamed. Copy the path from Catalog Explorer and check all 9 names. |
| `NO_SUCH_CATALOG` / `Catalog 'workspace' was not found` | Your catalog has another name. Set `CATALOG` in the Config cell. |
| `PERMISSION_DENIED` on `CREATE SCHEMA` or a table write | Use a catalog where you can create schemas. Do not put bronze, silver and gold in one schema: their table names overlap. |
| The file imported as a plain `.py` file, not a notebook | The first line must be `# Databricks notebook source`. Re-import via **Import** → *File*, or create a notebook and paste the contents. |
| `[CONFIG_NOT_AVAILABLE]` or a `WARN: could not ...` line from the Setup cell | Serverless refused a setting. For ANSI mode, expect `CAST_INVALID_INPUT` or `DIVIDE_BY_ZERO` errors later and report them. The Olist data itself casts cleanly. |
| `[NOT_IMPLEMENTED] ... sparkContext / rdd / cache ...` | Someone added an API serverless does not support to `src/`. Remove it, rebuild. The tests flag these. |
| `TABLE_OR_VIEW_NOT_FOUND` in a `%sql` cell | Run the *Register tables as views* cell first. Temporary views belong to the notebook session, so run it again after reconnecting. |
| Reviews fail with `Text '...' could not be parsed, unparsed text found at index 19` | That CSV has Windows (`\r\n`) row endings. Re-download it, or convert with `dos2unix`, then re-upload. |
| `WARN: cannot count records of ...` in the bronze data quality cell | Python could not open the Volume file, so the independent source-count check is skipped for that table. The other checks still run. |
| `AssertionError: N data quality check(s) FAILED` | `FAIL_ON_DQ = True` and a check failed. Query `olist_audit.dq_results` where `status = 'FAIL'` for the details. |
| `AnalysisException ... schema mismatch` on `dq_results` | The audit table has an older schema. Run `DROP TABLE workspace.olist_audit.dq_results` and re-run. |
| Query 8 plans show a different scan name, or the timings look equal | Expected: Databricks names scans differently and caches data. Compare the number of scans in the two plans rather than the seconds. |
| The run stops with a quota or "compute unavailable" message | Free Edition has usage limits. Wait and re-run, the notebook is safe to repeat. |
