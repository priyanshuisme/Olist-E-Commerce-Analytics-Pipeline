"""SQL safety guard for model-generated queries.

Pure: text in, GuardResult out. No Spark, no I/O, no config. Anything the LLM
produces must pass `check_sql` before it is executed, and what gets executed is
`GuardResult.sql` (comments stripped, LIMIT enforced), never the raw text.

Rules
  * exactly one statement, and it must be SELECT or WITH ... SELECT
  * no DDL/DML/admin keywords anywhere outside string literals
  * comments are stripped, and a comment that contains a semicolon or a
    forbidden keyword is rejected (it may be hiding a statement)
  * only allow-listed tables (CTE names are allowed), no qualified names such as
    parquet.`/path`, no table-valued functions
  * a LIMIT is added when missing and clamped when larger than the maximum

Two independent layers: a character scanner and keyword scan (cheap, strict),
then a real SQL parse (sqlglot) for statement type and table names.
"""
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

FORBIDDEN_KEYWORDS = (
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "TRUNCATE", "MERGE",
    "GRANT", "REVOKE", "CALL", "EXEC", "EXECUTE", "SET", "USE", "LOAD", "COPY",
    "REFRESH", "CACHE", "UNCACHE", "ANALYZE", "MSCK", "EXPORT", "VACUUM", "OPTIMIZE",
)
_FORBIDDEN_RE = re.compile(r"\b(" + "|".join(FORBIDDEN_KEYWORDS) + r")\b", re.IGNORECASE)
# Inside a comment a bare keyword is just prose ("to drop states"), so comments are
# only suspicious when they read like the start of a statement.
_COMMENT_STATEMENT_RE = re.compile(
    r"\b(INSERT\s+(INTO|OVERWRITE)|DELETE\s+FROM|DROP\s+(TABLE|VIEW|DATABASE|SCHEMA|FUNCTION)|"
    r"ALTER\s+(TABLE|VIEW|DATABASE)|CREATE\s+(OR\s+REPLACE\s+)?(TEMP(ORARY)?\s+)?(TABLE|VIEW|DATABASE|SCHEMA|FUNCTION)|"
    r"TRUNCATE\s+TABLE|MERGE\s+INTO|UPDATE\s+\w+\s+SET|GRANT\s+\w+|REVOKE\s+\w+)\b",
    re.IGNORECASE,
)
MAX_SQL_CHARS = 8000

# Functions that are plain SELECT expressions but escape the sandbox. reflect()
# and java_method() call arbitrary JVM static methods, e.g.
#   SELECT reflect('java.lang.System', 'getenv', 'GEMINI_API_KEY')
# would read the API key if the JVM inherited it from the shell. The input_file_*
# functions expose local file paths.
FORBIDDEN_FUNCTIONS = (
    "reflect", "java_method", "try_reflect", "call_function",
    "input_file_name", "input_file_block_start", "input_file_block_length",
)
_FUNCTION_RE = re.compile(r"\b(" + "|".join(FORBIDDEN_FUNCTIONS) + r")\s*\(", re.IGNORECASE)

# Statement types sqlglot may produce that we never allow anywhere in the tree.
_FORBIDDEN_NODES = tuple(
    getattr(exp, n) for n in (
        "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Merge", "Command", "Set",
        "Use", "TruncateTable", "Grant", "Copy", "Describe", "Show",
    ) if hasattr(exp, n)
)
_ROOT_TYPES = tuple(
    getattr(exp, n) for n in ("Select", "Union", "Intersect", "Except", "SetOperation") if hasattr(exp, n)
)


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    sql: str                      # SQL to execute (comments stripped, LIMIT enforced); "" if rejected
    reason: str                   # "ok" or why the query was rejected
    tables: Tuple[str, ...] = ()  # allow-listed tables the query reads
    limit_added: bool = False
    limit_clamped: bool = False


def _reject(reason: str) -> GuardResult:
    return GuardResult(False, "", reason)


def _scan(sql: str) -> Tuple[Optional[str], Optional[str], List[str], Optional[str]]:
    """One pass over the text, aware of quotes and comments.

    Returns (code, masked, comments, error). `code` is the SQL with comments
    replaced by a space. `masked` is the same string with the contents of quoted
    literals and identifiers replaced by 'x', so keyword and semicolon scans
    cannot be fooled by (or trip over) text inside quotes. Same length as `code`.
    """
    code: List[str] = []
    masked: List[str] = []
    comments: List[str] = []
    i, n = 0, len(sql)
    while i < n:
        c = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if c == "-" and nxt == "-":  # line comment
            j = sql.find("\n", i)
            j = n if j == -1 else j
            comments.append(sql[i + 2:j])
            code.append(" ")
            masked.append(" ")
            i = j
        elif c == "/" and nxt == "*":  # block comment
            j = sql.find("*/", i + 2)
            if j == -1:
                return None, None, comments, "unterminated block comment"
            comments.append(sql[i + 2:j])
            code.append(" ")
            masked.append(" ")
            i = j + 2
        elif c in ("'", '"', "`"):  # quoted literal or identifier
            quote, j, closed = c, i + 1, False
            while j < n:
                if sql[j] == "\\" and quote != "`":  # backslash escape (Spark)
                    j += 2
                    continue
                if sql[j] == quote:
                    if j + 1 < n and sql[j + 1] == quote:  # doubled quote
                        j += 2
                        continue
                    closed = True
                    break
                j += 1
            if not closed:
                return None, None, comments, "unterminated quote"
            literal = sql[i:j + 1]
            code.append(literal)
            masked.append(quote + "x" * (len(literal) - 2) + quote)
            i = j + 1
        else:
            code.append(c)
            masked.append(c)
            i += 1
    return "".join(code), "".join(masked), comments, None


def check_sql(sql: str, allowed_tables: Iterable[str], max_rows: int = 100) -> GuardResult:
    """Validate one model-generated SQL string. See the module docstring."""
    if not isinstance(sql, str) or not sql.strip():
        return _reject("empty query")
    if len(sql) > MAX_SQL_CHARS:
        return _reject(f"query too long (over {MAX_SQL_CHARS} characters)")

    code, masked, comments, error = _scan(sql)
    if error:
        return _reject(error)

    # Comments are stripped before execution, but one that carries a statement
    # (a semicolon, or text like "DROP TABLE x") is treated as hiding it.
    for text in comments:
        if ";" in text or _COMMENT_STATEMENT_RE.search(text):
            return _reject("comment contains statement-like content (possible hidden statement)")

    # Allow one trailing semicolon, nothing else.
    stripped = masked.rstrip()
    if stripped.endswith(";"):
        cut = len(stripped) - 1
        code, masked = code[:cut], masked[:cut]
    if ";" in masked:
        return _reject("multiple statements are not allowed")
    code = code.strip()
    masked = masked.strip()
    if not code:
        return _reject("empty query")

    first = re.match(r"(\w+)", masked)
    if not first or first.group(1).upper() not in ("SELECT", "WITH"):
        got = first.group(1) if first else masked[:20]
        return _reject(f"only SELECT or WITH ... SELECT queries are allowed (got {got!r})")
    forbidden = _FORBIDDEN_RE.search(masked)
    if forbidden:
        return _reject(f"forbidden keyword {forbidden.group(1).upper()}")
    function = _FUNCTION_RE.search(masked)
    if function:
        return _reject(f"function {function.group(1).lower()}() is not allowed")

    # Second layer: a real parse.
    try:
        parsed = sqlglot.parse(code, read="spark")
    except SqlglotError as e:
        return _reject(f"could not parse as Spark SQL: {str(e).splitlines()[0][:150]}")
    if len(parsed) != 1 or parsed[0] is None:
        return _reject("multiple statements are not allowed")
    root = parsed[0]
    if not isinstance(root, _ROOT_TYPES):
        return _reject(f"only SELECT queries are allowed (got {type(root).__name__})")
    if root.find(*_FORBIDDEN_NODES):
        return _reject("query contains a non-SELECT operation")

    allowed = {t.lower() for t in allowed_tables}
    ctes = {c.alias_or_name.lower() for c in root.find_all(exp.CTE)}
    used = set()
    for table in root.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            return _reject("table-valued functions are not allowed")
        if table.db or table.catalog:
            return _reject(f"qualified table names are not allowed ({table.sql()!r})")
        name = table.name.lower()
        if name in ctes:
            continue
        if name not in allowed:
            return _reject(f"unknown table {table.name!r}; allowed tables: {', '.join(sorted(allowed))}")
        used.add(name)

    # LIMIT: add if missing, clamp if too large.
    limit = root.args.get("limit")
    limit_added = limit_clamped = False
    if limit is None:
        code = f"{code}\nLIMIT {max_rows}"
        limit_added = True
    else:
        value = limit.expression
        if not (isinstance(value, exp.Literal) and value.is_int):
            return _reject("LIMIT must be a plain integer")
        if int(value.this) > max_rows:
            clamped, n = re.subn(r"(?is)\blimit\s+\d+\s*$", f"LIMIT {max_rows}", code)
            if n != 1:
                return _reject(f"LIMIT must be at most {max_rows} and be the last clause")
            code, limit_clamped = clamped, True
    return GuardResult(True, code, "ok", tuple(sorted(used)), limit_added, limit_clamped)
