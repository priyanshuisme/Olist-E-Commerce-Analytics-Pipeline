"""Build databricks/olist_pipeline.py, a single self-contained Databricks notebook.

    python databricks/build_notebook.py            # (re)generate the notebook
    python databricks/build_notebook.py --check    # exit 1 if the committed notebook is out of date

Why generate one file instead of uploading src/ to the workspace? On Databricks
Free Edition (serverless only) a single imported file is the most reliable
option: there is no sys.path setup, no workspace-files/Repos step to forget, no
stale uploaded copy, and "Run all" just works. To avoid copy-paste drift the
notebook is never edited by hand: the transformation and data quality code is
copied verbatim from src/silver.py, src/gold.py and src/dq.py, the constants
from config.py, the queries from sql/analysis.sql. The tests rebuild the
notebook and fail if the committed file differs.
"""
import argparse
import ast
import re
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import notebook_tools as nt  # noqa: E402
from notebook_tools import Cell  # noqa: E402
from src.sql_runner import Query, parse_queries  # noqa: E402

OUTPUT = HERE / "olist_pipeline.py"

# Constants copied from config.py (by name, with the comment block above each).
CONFIG_NAMES = [
    "RAW_FILES", "MULTILINE_TABLES", "GOLD_ORDER_STATUSES", "TOP_N",
    "_schema", "_strings",
    "FRESHNESS_MAX_AGE_DAYS", "FRESHNESS_REFERENCE_DATE",
    "TABLE_KEYS", "REFERENTIAL_RULES", "RECON_NOTES", "EXPECTED_SCHEMAS",
]


class BuildError(Exception):
    pass


# --- reading source files ------------------------------------------------------
def _comment_block_above(lines: List[str], lineno: int) -> List[str]:
    """Contiguous '#' comment lines directly above a statement (1-based lineno)."""
    block: List[str] = []
    i = lineno - 2
    while i >= 0 and lines[i].lstrip().startswith("#"):
        block.insert(0, lines[i])
        i -= 1
    return block


def module_body(path: Path) -> str:
    """A module's source without its docstring. Refuses code that needs the repo."""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in {"src", "config"}:
            raise BuildError(f"{path.name} imports {node.module!r}: not self-contained, cannot be inlined")
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] in {"src", "config"} for a in node.names):
            raise BuildError(f"{path.name} imports the repo: not self-contained, cannot be inlined")
    lines = text.split("\n")
    first = tree.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        lines = lines[first.end_lineno:]  # drop the docstring
    return "\n".join(lines).strip("\n")


def pick_from(path: Path, names: List[str]) -> str:
    """Top-level assignments / functions of `path` with the given names, in file order."""
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    wanted, found = set(names), set()
    chunks = []
    for node in ast.parse(text).body:
        defined = set()
        if isinstance(node, ast.FunctionDef):
            defined = {node.name}
        elif isinstance(node, ast.Assign):
            defined = {t.id for t in node.targets if isinstance(t, ast.Name)}
        if defined & wanted:
            found |= defined & wanted
            chunks.append("\n".join(_comment_block_above(lines, node.lineno) + [ast.get_source_segment(text, node)]))
    if found != wanted:
        raise BuildError(f"{path.name} no longer defines: {', '.join(sorted(wanted - found))}")
    return "\n\n".join(chunks)


def top_level_names(source: str) -> set:
    """Names a chunk of code defines at top level (functions, classes, variables)."""
    names = set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                names |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.For):  # loop variables become globals in a notebook
            names |= {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
    return names


def inlined(label: str, source: str) -> str:
    banner = (f"# Inlined verbatim from {label} by databricks/build_notebook.py.\n"
              f"# Do not edit here: change {label} and rebuild the notebook.\n\n")
    return banner + source


# --- hand-written cells (the Databricks-specific wiring) ----------------------------
TITLE_MD = """\
# Olist e-commerce pipeline on Databricks: bronze → silver → gold, data quality, SQL analysis

**This notebook is generated** by `databricks/build_notebook.py` from `src/silver.py`, `src/gold.py`, `src/dq.py`,
`config.py` and `sql/analysis.sql`, so it always matches the local pipeline. Do not edit it here: change the source
file, rebuild, and re-import (see `databricks/README.md`).

**Before you run**
1. Upload the 9 Olist CSV files to a Unity Catalog **Volume**.
2. Edit `VOLUME_PATH` (and, if you like, the catalog and schema names) in the **Config** cell below.
3. Attach **Serverless** compute and choose **Run all**.

| Layer | What it does | Output (Delta tables) |
|---|---|---|
| Bronze | CSV files as-is, every column a string | `<catalog>.olist_bronze.*` |
| Silver | types, dates, de-duplication, English categories, wide `order_details` | `<catalog>.olist_silver.*` |
| Gold | daily/monthly sales, delivery delay, top customers/sellers, payment mix | `<catalog>.olist_gold.*` |
| Audit | one row per data quality check, appended on every run | `<catalog>.olist_audit.dq_results` |

Revenue is `SUM(price)` of delivered orders. Payments are aggregated per order before the join, and the repeated
`order_payment_*` columns must never be summed."""

CONFIG_CODE = '''\
# ---- EDIT THIS --------------------------------------------------------------
# Folder (a Unity Catalog Volume) that holds the 9 Olist CSV files. Find it in
# Catalog Explorer: your catalog > schema > Volumes > your volume > copy the path.
VOLUME_PATH = "/Volumes/workspace/default/olist_raw"  # <-- change me

# ---- Where the Delta tables are created ---------------------------------------
# "workspace" is the default catalog in Databricks Free Edition.
CATALOG = "workspace"
BRONZE_SCHEMA = "olist_bronze"
SILVER_SCHEMA = "olist_silver"
GOLD_SCHEMA = "olist_gold"
DQ_AUDIT_SCHEMA = "olist_audit"

# ---- Usually leave as is -------------------------------------------------------
TABLE_FORMAT = "delta"  # the one storage difference from the local pipeline, which writes Parquet
FAIL_ON_DQ = False      # True: raise an error at the end if any data quality check FAILED'''

SETUP_CODE = '''\
import csv
import os
import re
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

from pyspark.sql import functions as F


def log(message: str) -> None:
    """Timestamped progress line (the pure transformation code does no logging)."""
    print(f"{datetime.now(timezone.utc):%H:%M:%S} | {message}")


# Session settings, so results match the local run. Serverless accepts only a
# short list of Spark settings and these two are on it. Each is tried on its own
# so a rejection is reported instead of stopping the notebook.
# - UTC: timestamps are parsed and truncated to dates in UTC, whatever the workspace default.
# - ANSI off: serverless defaults to ANSI mode, where a bad value in a cast or a divide by zero
#   raises an error instead of giving NULL. The pipeline relies on the NULL behaviour.
try:
    spark.conf.set("spark.sql.session.timeZone", "UTC")
except Exception as e:
    print(f"WARN: could not set the session time zone ({type(e).__name__}); using the workspace default")
try:
    spark.conf.set("spark.sql.ansi.enabled", "false")
except Exception as e:
    print(f"WARN: could not turn ANSI mode off ({type(e).__name__}); casts of bad values will raise errors")'''

LIBRARY_MD = """\
## Library code

The next four cells define the functions the pipeline uses. They are copied from the repository (`src/silver.py`,
`src/gold.py`, `src/dq.py`, `config.py`) plus a small Databricks I/O adapter. They only define things, so they run
in a second. The pipeline starts at **Run the pipeline** below."""

RUN_MD = """\
## Run the pipeline

Each layer reads the previous layer's **Delta tables**, writes its own, and is followed by its data quality checks.
Every check result is appended to `olist_audit.dq_results` with a run id, so history accumulates across runs."""

PREFLIGHT_CODE = '''\
# Fail early, with a clear message, if the CSVs are not where VOLUME_PATH says.
missing = [f for f in RAW_FILES.values() if not os.path.isfile(os.path.join(VOLUME_PATH, f))]
if missing:
    raise FileNotFoundError(
        f"Missing in {VOLUME_PATH}: {', '.join(missing)}. Upload the 9 Olist CSV files to that Volume "
        "and check VOLUME_PATH in the Config cell."
    )

# One schema per layer (a no-op if they already exist).
ensure_schemas(spark, CATALOG, [BRONZE_SCHEMA, SILVER_SCHEMA, GOLD_SCHEMA, DQ_AUDIT_SCHEMA])

# Identify this run; stamped on every data quality result.
_started = datetime.now(timezone.utc)
RUN = RunInfo(run_id=f"{_started:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}", run_timestamp=_started)

# The rules the checks need, built from the constants above (same as src/pipeline.py).
RULES = DQRules(
    table_keys=TABLE_KEYS,
    expected_schemas=EXPECTED_SCHEMAS,
    delivered_statuses=GOLD_ORDER_STATUSES,
    freshness_max_age_days=FRESHNESS_MAX_AGE_DAYS,
    freshness_reference=(
        date.fromisoformat(FRESHNESS_REFERENCE_DATE) if FRESHNESS_REFERENCE_DATE else _started.date()
    ),
    referential_rules=REFERENTIAL_RULES,
    recon_notes=RECON_NOTES,
)

AUDIT_TABLE = table_name(CATALOG, DQ_AUDIT_SCHEMA, "dq_results")
ALL_DQ_ROWS = []


def record_dq(layer: str, rows: list) -> None:
    """Append one layer's check results to the audit table and print the failures."""
    append_table(results_to_df(spark, rows), AUDIT_TABLE, TABLE_FORMAT)
    ALL_DQ_ROWS.extend(rows)
    failures = [r for r in rows if r["status"] == FAIL]
    for r in failures:
        print(format_failure(r))
    log(f"DQ {layer}: {len(rows)} checks, {len(rows) - len(failures)} passed, {len(failures)} FAILED")


log(f"run {RUN.run_id}: reading from {VOLUME_PATH}, writing {TABLE_FORMAT} tables to catalog '{CATALOG}'")'''

BRONZE_CODE = '''\
# BRONZE: raw CSV -> Delta table, content unchanged (every column stays a string).
log("=== BRONZE ===")
for table, filename in RAW_FILES.items():
    # Reviews hold multiline quoted comments, so they need multiLine parsing.
    df = read_csv(spark, os.path.join(VOLUME_PATH, filename), multiline=table in MULTILINE_TABLES)
    rows = write_table(df, table_name(CATALOG, BRONZE_SCHEMA, table), TABLE_FORMAT)
    log(f"bronze.{table:<22} rows={rows}")'''

DQ_BRONZE_CODE = '''\
# Data quality after bronze: row counts must match the source files.
bronze = read_tables(spark, CATALOG, BRONZE_SCHEMA, RAW_FILES)

# The source count uses Python's csv module, an independent parser, so the check
# is a real cross-check of Spark's CSV reader. Volumes can be read like local files.
source_counts = {}
for table, filename in RAW_FILES.items():
    try:
        source_counts[table] = count_csv_records(os.path.join(VOLUME_PATH, filename))
    except OSError as e:
        print(f"WARN: cannot count records of {filename} with the csv module ({e}); skipping its count check")

record_dq("bronze", bronze_checks(RUN, bronze, source_counts, RULES))'''

SILVER_CODE = '''\
# SILVER: types, dates, de-duplication, English categories, and the wide order_details table.
log("=== SILVER ===")
bronze = read_tables(spark, CATALOG, BRONZE_SCHEMA, RAW_FILES)
rows_in = {name: df.count() for name, df in bronze.items()}

written = write_tables(build_silver(bronze), CATALOG, SILVER_SCHEMA, TABLE_FORMAT)

# The transformations are pure and cannot log, so report what cleaning removed
# (null keys + duplicates) by comparing bronze with silver row counts.
for name, rows_out in written.items():
    if name in rows_in:
        log(f"silver.{name:<20} in={rows_in[name]:<8} out={rows_out:<8} removed={rows_in[name] - rows_out}")
    else:
        log(f"silver.{name:<20} out={rows_out}")'''

DQ_SILVER_CODE = '''\
# Data quality after silver: bronze vs silver counts (with the expected differences),
# keys, nulls, duplicates, schema, freshness and referential integrity.
bronze = read_tables(spark, CATALOG, BRONZE_SCHEMA, RAW_FILES)
silver_tables = read_tables(spark, CATALOG, SILVER_SCHEMA, EXPECTED_SCHEMAS["silver"])
record_dq("silver", silver_checks(RUN, bronze, silver_tables, RULES))'''

GOLD_CODE = '''\
# GOLD: business aggregates over delivered orders.
log("=== GOLD ===")
silver_inputs = read_tables(spark, CATALOG, SILVER_SCHEMA, ["order_details", "order_payments", "orders"])
gold_tables = build_gold(silver_inputs, GOLD_ORDER_STATUSES, TOP_N)
write_tables(gold_tables, CATALOG, GOLD_SCHEMA, TABLE_FORMAT)
for name, df in gold_tables.items():
    log(f"gold.{name:<34} rows={spark.table(table_name(CATALOG, GOLD_SCHEMA, name)).count()}")'''

DQ_GOLD_CODE = '''\
# Data quality after gold: gold must reconcile with silver, and revenue must add up.
silver_inputs = read_tables(spark, CATALOG, SILVER_SCHEMA, ["orders", "order_items", "order_details", "order_payments"])
gold_stored = read_tables(spark, CATALOG, GOLD_SCHEMA, EXPECTED_SCHEMAS["gold"])
record_dq("gold", gold_checks(RUN, silver_inputs, gold_stored, RULES))'''

DQ_SUMMARY_CODE = '''\
# Data quality summary for this run.
summary_lines, n_failed = summarize(ALL_DQ_ROWS)
print("\\n".join(summary_lines))

audit_run = spark.table(AUDIT_TABLE).where(F.col("run_id") == RUN.run_id)
display(audit_run.groupBy("layer", "status").count().orderBy("layer", "status"))
display(audit_run.where(F.col("status") == "FAIL"))  # empty when every check passed

if FAIL_ON_DQ and n_failed:
    raise AssertionError(f"{n_failed} data quality check(s) FAILED (run {RUN.run_id}); see {AUDIT_TABLE}")'''

SQL_MD = """\
## SQL analysis

The queries below are copied from `sql/analysis.sql`, one per cell, and run against the silver and gold Delta tables.
The next cell registers those tables as temporary views named after the tables (`order_details`, `sales_monthly`,
`sellers`, ...), so the SQL is exactly the same as in the local project. Each query starts with a comment that explains
the business question and why the technique was chosen."""

VIEWS_CODE = '''\
# Make the tables addressable by their short names, as the queries expect.
for _schema_name, _tables in [(SILVER_SCHEMA, EXPECTED_SCHEMAS["silver"]), (GOLD_SCHEMA, EXPECTED_SCHEMAS["gold"])]:
    for _table in _tables:
        spark.table(table_name(CATALOG, _schema_name, _table)).createOrReplaceTempView(_table)
log("registered views: " + ", ".join([*EXPECTED_SCHEMAS["silver"], *EXPECTED_SCHEMAS["gold"]]))'''

VARIANTS_INTRO = """\
Query {num} is written two ways (an unoptimized and an optimized version). The cell below shows both physical plans,
times them, and checks that they return the same rows. The key number in each plan is how many times the big table is
scanned. Timings on a shared serverless cluster (and cached data) are noisy, so trust the plans more than the seconds."""

VARIANTS_CODE = '''\
# Query {num}: the same question written two ways. Compare plans, timings and results.
VARIANTS_{num} = {{
{entries}
}}
VARIANT_RESULTS_{num} = {{}}
for _qid, _sql in VARIANTS_{num}.items():
    _df = spark.sql(_sql)
    print(f"----- {{_qid}}: physical plan -----")
    _df.explain("formatted")
    _df.collect()  # warm-up run, not timed
    _seconds = []
    for _ in range(3):
        _start = time.perf_counter()
        _rows = _df.collect()
        _seconds.append(time.perf_counter() - _start)
    VARIANT_RESULTS_{num}[_qid] = [tuple(r) for r in _rows]
    print(f"{{_qid}}: median {{sorted(_seconds)[1]:.2f}}s over 3 runs, {{len(_rows)}} rows")
_first = next(iter(VARIANT_RESULTS_{num}.values()))
IDENTICAL_{num} = all(v == _first for v in VARIANT_RESULTS_{num}.values())
print("identical results across the variants:", IDENTICAL_{num})'''


# --- assembly ---------------------------------------------------------------------
def query_cells(queries: Dict[str, Query]) -> List[Cell]:
    """One %sql cell per query, plus a comparison cell for queries that come in variants (8a/8b)."""
    cells: List[Cell] = []
    groups: Dict[str, List[Query]] = {}
    for q in queries.values():
        m = re.fullmatch(r"(\d+)([a-z]+)", q.id)
        if m:
            groups.setdefault(m.group(1), []).append(q)
    done = set()
    for q in queries.values():
        cells.append(Cell("sql", q.sql, f"Query {q.id}: {q.title}"))
        m = re.fullmatch(r"(\d+)[a-z]+", q.id)
        if m and m.group(1) not in done and q is groups[m.group(1)][-1]:
            num = m.group(1)
            done.add(num)
            variants = groups[num]
            for v in variants:
                if "\\" in v.sql or '"""' in v.sql:
                    raise BuildError(f"query {v.id} contains a backslash or triple quote; cannot embed it as a string")
            entries = ",\n".join(f'    "{v.id}": """\n{v.sql}\n"""' for v in variants)
            cells.append(Cell("md", VARIANTS_INTRO.format(num=num), None))
            cells.append(Cell("python", VARIANTS_CODE.format(num=num, entries=entries), f"Compare the variants of query {num}"))
    return cells


def build_cells() -> List[Cell]:
    silver_src = module_body(ROOT / "src" / "silver.py")
    gold_src = module_body(ROOT / "src" / "gold.py")
    dq_src = module_body(ROOT / "src" / "dq.py")
    config_src = pick_from(ROOT / "config.py", CONFIG_NAMES)
    io_src = module_body(HERE / "dbx_io.py") + "\n\n\n" + pick_from(ROOT / "src" / "io_utils.py", ["count_csv_records"])

    chunks = {"config.py": config_src, "src/silver.py": silver_src, "src/gold.py": gold_src,
              "src/dq.py": dq_src, "databricks/dbx_io.py": io_src}
    owner: Dict[str, str] = {}
    for label, src in chunks.items():  # two files defining the same name would silently shadow each other
        for name in top_level_names(src):
            if name in owner and not name.startswith("__"):
                raise BuildError(f"name {name!r} is defined in both {owner[name]} and {label}")
            owner[name] = label

    queries = parse_queries((ROOT / "sql" / "analysis.sql").read_text(encoding="utf-8"))

    cells = [
        Cell("md", TITLE_MD),
        Cell("python", CONFIG_CODE, nt.CONFIG_TITLE),
        Cell("python", SETUP_CODE, "Setup: imports and session settings"),
        Cell("md", LIBRARY_MD),
        Cell("python", inlined("config.py", config_src), "Library: constants from config.py"),
        Cell("python", inlined("src/silver.py", silver_src), "Library: silver transformations"),
        Cell("python", inlined("src/gold.py", gold_src), "Library: gold aggregations"),
        Cell("python", inlined("src/dq.py", dq_src), "Library: data quality checks"),
        Cell("python", inlined("databricks/dbx_io.py and src/io_utils.py", io_src), "Library: Databricks I/O (Delta tables)"),
        Cell("md", RUN_MD),
        Cell("python", PREFLIGHT_CODE, "Preflight: check files, create schemas, start run"),
        Cell("python", BRONZE_CODE, "Bronze: CSV to Delta"),
        Cell("python", DQ_BRONZE_CODE, "Data quality: bronze"),
        Cell("python", SILVER_CODE, "Silver: clean and join"),
        Cell("python", DQ_SILVER_CODE, "Data quality: silver"),
        Cell("python", GOLD_CODE, "Gold: aggregates"),
        Cell("python", DQ_GOLD_CODE, "Data quality: gold"),
        Cell("python", DQ_SUMMARY_CODE, "Data quality: summary"),
        Cell("md", SQL_MD),
        Cell("python", VIEWS_CODE, "Register tables as views"),
    ]
    cells += query_cells(queries)

    # Hand-written cells share one namespace with the inlined library code. A name
    # reused by accident (this once happened with AUDIT_SCHEMA) silently breaks the
    # library, so refuse to build if a notebook cell defines a library name.
    library_cells = {c.title for c in cells if c.title and c.title.startswith("Library:")}
    for cell in cells:
        if cell.kind == "python" and cell.title not in library_cells:
            clash = top_level_names(cell.text) & set(owner)
            if clash:
                raise BuildError(f"cell {cell.title!r} redefines library name(s) {sorted(clash)} (from {sorted({owner[n] for n in clash})})")
    return cells


def build() -> str:
    return nt.render(build_cells())


def main() -> int:
    p = argparse.ArgumentParser(description="Generate the self-contained Databricks notebook")
    p.add_argument("--check", action="store_true", help="do not write; exit 1 if the committed notebook is out of date")
    args = p.parse_args()
    text = build()
    if args.check:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
        if current != text:
            print(f"{OUTPUT.relative_to(ROOT)} is out of date: run python databricks/build_notebook.py", file=sys.stderr)
            return 1
        print(f"{OUTPUT.relative_to(ROOT)} is up to date")
        return 0
    OUTPUT.write_text(text, encoding="utf-8")
    cells = nt.parse(text)
    print(f"wrote {OUTPUT.relative_to(ROOT)}: {len(cells)} cells "
          f"({sum(c.kind == 'sql' for c in cells)} %sql, {sum(c.kind == 'python' for c in cells)} python, "
          f"{sum(c.kind == 'md' for c in cells)} %md), {len(text.splitlines())} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
