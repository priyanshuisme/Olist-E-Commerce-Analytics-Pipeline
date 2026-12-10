"""Read, render, check and locally run a Databricks "source format" notebook.

Used by build_notebook.py (render), the tests and validate_local.py. Nothing
here needs Databricks: the checks are static (AST / pyflakes), and run_locally
executes the notebook's Python and %sql cells on a local SparkSession.

Source format recap (what Databricks imports and exports for a .py notebook):

    # Databricks notebook source
    # DBTITLE 1,Optional cell title
    <python code>

    # COMMAND ----------

    # MAGIC %md
    # MAGIC Markdown text

    # COMMAND ----------

    # MAGIC %sql
    # MAGIC SELECT 1
"""
import ast
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

HEADER = "# Databricks notebook source"
SEPARATOR = "# COMMAND ----------"
MAGIC = "# MAGIC"
CONFIG_TITLE = "Config"  # the cell whose variables a local run is allowed to override

# Names Databricks provides in every notebook (never defined by the notebook itself).
DATABRICKS_GLOBALS = ["spark", "display", "dbutils"]

# Serverless compute only accepts a short list of Spark settings. These are the
# ones the notebook sets (both are allowed); anything else would be rejected.
ALLOWED_CONF_KEYS = {"spark.sql.session.timeZone", "spark.sql.ansi.enabled"}


@dataclass(frozen=True)
class Cell:
    kind: str   # "python" | "md" | "sql"
    text: str   # code / markdown / SQL, without the "# MAGIC" prefixes
    title: Optional[str] = None


# --- render / parse ------------------------------------------------------------
def render(cells: List[Cell]) -> str:
    """Cells -> notebook source text."""
    chunks = []
    for cell in cells:
        lines = []
        if cell.title:
            lines.append(f"# DBTITLE 1,{cell.title}")
        if cell.kind == "python":
            lines.append(cell.text.rstrip("\n"))
        else:
            lines.append(f"{MAGIC} %{cell.kind}")
            lines += [f"{MAGIC} {ln}".rstrip() for ln in cell.text.rstrip("\n").split("\n")]
        chunks.append("\n".join(lines))
    # Same layout as Databricks' own export: the first cell follows the header
    # directly and a blank line surrounds each separator.
    return HEADER + "\n" + f"\n\n{SEPARATOR}\n\n".join(chunks) + "\n"


def parse(text: str) -> List[Cell]:
    """Notebook source text -> cells (inverse of render)."""
    lines = text.split("\n")
    if not lines or lines[0].strip() != HEADER:
        raise ValueError(f"not a Databricks source notebook: first line must be {HEADER!r}")
    body = "\n".join(lines[1:])
    cells = []
    for chunk in re.split(rf"^{re.escape(SEPARATOR)}\s*$", body, flags=re.MULTILINE):
        chunk_lines = chunk.strip("\n").split("\n")
        if not "".join(chunk_lines).strip():
            continue
        title = None
        if chunk_lines[0].startswith("# DBTITLE"):
            title = chunk_lines[0].split(",", 1)[1] if "," in chunk_lines[0] else ""
            chunk_lines = chunk_lines[1:]
        first = chunk_lines[0].strip() if chunk_lines else ""
        magic = re.fullmatch(rf"{MAGIC} %(md|sql)", first)
        if magic:
            kind = magic.group(1)
            rest = []
            for ln in chunk_lines[1:]:
                if ln.startswith(MAGIC + " "):
                    rest.append(ln[len(MAGIC) + 1:])
                elif ln.strip() == MAGIC:
                    rest.append("")
                else:
                    raise ValueError(f"line in a %{kind} cell without the '# MAGIC' prefix: {ln!r}")
            cells.append(Cell(kind, "\n".join(rest), title))
        else:
            cells.append(Cell("python", "\n".join(chunk_lines), title))
    return cells


# --- static checks ---------------------------------------------------------------
def python_source(cells: List[Cell]) -> str:
    """All Python cells joined, in order (what a Run All executes)."""
    return "\n\n".join(c.text for c in cells if c.kind == "python")


def undefined_names(cells: List[Cell]) -> List[str]:
    """Names used but never defined (pyflakes), e.g. a call to a function that does not exist."""
    from pyflakes import checker, messages

    tree = ast.parse(python_source(cells))
    bad = (messages.UndefinedName, messages.UndefinedLocal, messages.UndefinedExport, messages.ImportStarUsed)
    found = checker.Checker(tree, filename="notebook", builtins=DATABRICKS_GLOBALS).messages
    return [f"line {m.lineno}: {m.message % m.message_args}" for m in found if isinstance(m, bad)]


def serverless_problems(cells: List[Cell]) -> List[str]:
    """Constructs that fail or misbehave on Databricks serverless compute (static scan)."""
    banned_attrs = {
        "sparkContext": "no SparkContext on serverless", "_sc": "no SparkContext on serverless",
        "rdd": "RDD APIs are not supported", "_jdf": "no JVM access (Spark Connect)",
        "_jvm": "no JVM access (Spark Connect)", "_jsc": "no JVM access (Spark Connect)",
        "cache": "DataFrame.cache() is not supported", "persist": "DataFrame.persist() is not supported",
        "unpersist": "cache/persist are not supported", "checkpoint": "checkpoint is not supported",
        "localCheckpoint": "checkpoint is not supported", "builder": "do not build a SparkSession; use the provided spark",
    }
    problems = []
    for cell_no, cell in enumerate((c for c in cells if c.kind == "python"), 1):
        for node in ast.walk(ast.parse(cell.text)):
            where = f"python cell {cell_no} line {getattr(node, 'lineno', '?')}"
            if isinstance(node, ast.Attribute) and node.attr in banned_attrs:
                problems.append(f"{where}: .{node.attr}: {banned_attrs[node.attr]}")
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                if name == "set" and isinstance(fn, ast.Attribute) and ast.unparse(fn.value).endswith("conf"):
                    key = node.args[0] if node.args else None
                    if not (isinstance(key, ast.Constant) and key.value in ALLOWED_CONF_KEYS):
                        problems.append(f"{where}: spark.conf.set with a setting serverless may reject: {ast.unparse(node)[:80]}")
                if name == "open":  # writing to a local disk is not available; reading a Volume is fine
                    mode = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg == "mode"), None)
                    if isinstance(mode, ast.Constant) and any(ch in str(mode.value) for ch in "wax+"):
                        problems.append(f"{where}: open(..., {mode.value!r}) writes to a local file")
                if name in {"makedirs", "mkdir", "remove", "rmtree", "unlink", "to_csv", "to_parquet"}:
                    problems.append(f"{where}: {name}() touches a local filesystem")
            if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                    and re.match(r"(dbfs:/|/dbfs/|/tmp/|file:/)", node.value):
                problems.append(f"{where}: path {node.value!r} is not available on serverless (use a Volume or a table)")
    return problems


def defined_names(cells: List[Cell]) -> set:
    """Top-level functions, classes and variables the notebook defines."""
    names = set()
    for node in ast.parse(python_source(cells)).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


# --- local execution -------------------------------------------------------------
def default_display(obj, *_, **__) -> None:
    """Stand-in for Databricks display(): show a DataFrame as text."""
    obj.show(20, truncate=False)


def run_locally(spark, cells: List[Cell], overrides: Optional[Dict[str, object]] = None,
                display: Callable = default_display, on_cell: Optional[Callable[[int, Cell], None]] = None) -> dict:
    """Execute the notebook on a local SparkSession and return its global namespace.

    Python cells run in one shared namespace (like a notebook). Right after the
    cell titled "Config" the `overrides` are applied (for example VOLUME_PATH,
    CATALOG="spark_catalog", TABLE_FORMAT="parquet"), and every cell after it
    sees them. %sql cells run through spark.sql; %md cells are skipped.
    """
    g: dict = {"__name__": "__notebook__", "spark": spark, "display": display}
    overrides = overrides or {}
    applied = not overrides
    for i, cell in enumerate(cells):
        if on_cell:
            on_cell(i, cell)
        if cell.kind == "python":
            exec(compile(cell.text, f"<notebook cell {i}: {cell.title or ''}>", "exec"), g)
            if not applied and cell.title == CONFIG_TITLE:
                g.update(overrides)
                applied = True
        elif cell.kind == "sql":
            df = spark.sql(cell.text)
            g.setdefault("SQL_RESULTS", {})[cell.title or f"cell {i}"] = df.count()
    if not applied:
        raise RuntimeError(f"overrides given but no python cell titled {CONFIG_TITLE!r} was found")
    return g
