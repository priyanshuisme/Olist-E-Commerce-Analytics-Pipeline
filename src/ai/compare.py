"""Compare two query results for the evaluation (pure).

Order-insensitive for rows and columns, numeric tolerance, values not column
names: the generated query may name or order its columns differently, or add an
extra helpful column, and still be correct if it contains the expected values.
"""
import itertools
import math
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import List, Optional, Sequence

REL_TOL = 1e-6   # relative: 13,221,498.11 vs 13,221,498 passes
ABS_TOL = 0.011  # absolute: 6.77 vs 6.78 passes, 6.77 vs 6.8 does not


@dataclass(frozen=True)
class CompareResult:
    match: bool
    reason: str = ""
    extra_columns: int = 0  # columns in the actual result that the reference did not have


def normalize_cell(v):
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float, Decimal)):
        return float(v)
    if isinstance(v, (date, datetime)):
        return v.isoformat()[:10] if not isinstance(v, datetime) else v.isoformat(sep=" ")
    return str(v).strip()


def cells_equal(a, b, rel_tol: float = REL_TOL, abs_tol: float = ABS_TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    return a == b


def _rows_equal(r1: Sequence, r2: Sequence) -> bool:
    return len(r1) == len(r2) and all(cells_equal(x, y) for x, y in zip(r1, r2))


def _multiset_equal(rows_a: List[tuple], rows_b: List[tuple]) -> bool:
    """Every row in A pairs with a distinct equal row in B (order ignored)."""
    if len(rows_a) != len(rows_b):
        return False
    unused = list(rows_b)
    for ra in rows_a:
        for i, rb in enumerate(unused):
            if _rows_equal(ra, rb):
                del unused[i]
                break
        else:
            return False
    return True


def compare_results(
    expected_columns: Sequence[str], expected_rows: Sequence[Sequence],
    actual_columns: Sequence[str], actual_rows: Sequence[Sequence],
) -> CompareResult:
    exp_rows = [tuple(normalize_cell(c) for c in r) for r in expected_rows]
    act_rows = [tuple(normalize_cell(c) for c in r) for r in actual_rows]
    if len(exp_rows) != len(act_rows):
        return CompareResult(False, f"row count differs: expected {len(exp_rows)}, got {len(act_rows)}")
    n_exp, n_act = len(expected_columns), len(actual_columns)
    if n_act < n_exp:
        return CompareResult(False, f"fewer columns than expected: expected {n_exp}, got {n_act}")
    if not exp_rows:
        return CompareResult(True, "both empty", n_act - n_exp)

    # For each expected column, which actual columns hold the same multiset of values?
    candidates: List[List[int]] = []
    for j in range(n_exp):
        exp_col = [(r[j],) for r in exp_rows]
        matches = [i for i in range(n_act) if _multiset_equal(exp_col, [(r[i],) for r in act_rows])]
        if not matches:
            return CompareResult(False, f"values of expected column {j + 1} ({expected_columns[j]}) not found in any returned column")
        candidates.append(matches)

    # Rows must also line up across columns, so check whole projected rows.
    for combo in itertools.product(*candidates):
        if len(set(combo)) < len(combo):
            continue
        projected = [tuple(r[i] for i in combo) for r in act_rows]
        if _multiset_equal(exp_rows, projected):
            return CompareResult(True, "match", n_act - n_exp)
    return CompareResult(False, "each column's values exist but the rows do not line up (wrong grouping or pairing)")


def summarize_eval(entries: List[dict]) -> dict:
    """Aggregate per-question eval entries into the report numbers (pure).

    Each entry needs: difficulty, correct (bool), status, retried (bool), guard_rejections (int)."""
    def acc(items):
        return {"correct": sum(e["correct"] for e in items), "total": len(items),
                "accuracy": round(sum(e["correct"] for e in items) / len(items), 3) if items else None}

    by_difficulty = {}
    for level in dict.fromkeys(e["difficulty"] for e in entries):
        by_difficulty[level] = acc([e for e in entries if e["difficulty"] == level])
    return {
        "overall": acc(entries),
        "by_difficulty": by_difficulty,
        "guard_rejections": sum(e["guard_rejections"] for e in entries),
        "questions_with_a_guard_rejection": sum(e["guard_rejections"] > 0 for e in entries),
        "retries_used": sum(e["retried"] for e in entries),
        "status_counts": {s: sum(e["status"] == s for e in entries) for s in dict.fromkeys(e["status"] for e in entries)},
    }


def guess_failure_reason(status: str, error: Optional[str], generated_sql: Optional[str], reference_sql: str,
                         compare_reason: str) -> str:
    """A heuristic label for why a question failed (a hint for a human, not a verdict)."""
    gen, ref = (generated_sql or "").lower(), reference_sql.lower()
    if status == "rejected":
        return f"blocked by the SQL guard ({error})"
    if status == "unanswerable":
        return "model said it could not answer"
    if status == "error":
        return f"SQL or model error ({error})"
    if "delivered" in ref and "'delivered'" not in gen and "sales_" not in gen and "payment_type_mix" not in gen:
        return "missing the delivered-orders filter"
    if "is not null" in ref and "is not null" not in gen:
        return "did not exclude NULL (undelivered) delivery values"
    if "distinct order_id" in ref and "distinct order_id" not in gen and "distinct" not in gen:
        return "counted items instead of distinct orders (no per-order de-duplication)"
    if "order_payment" in gen:
        return "used the repeated order_payment_* columns"
    if "customer_id" in gen and "customer_unique_id" not in gen:
        return "used customer_id instead of customer_unique_id"
    if compare_reason.startswith("row count"):
        return "returned a different number of rows (grain, filter or LIMIT differs)"
    return "different values: a metric or definition differs from the reference"
