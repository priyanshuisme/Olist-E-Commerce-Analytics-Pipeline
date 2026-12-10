"""Checks that a model-written summary only uses numbers found in the query result.

Pure. The summarizer is told to use only the returned rows, and this verifies it:
every number in the summary must match a value in the result (allowing rounding
and 'thousand'/'million' style rescaling), the question, or the row count.
"""
import re
from datetime import date, datetime
from decimal import Decimal
from typing import List, Sequence, Set

_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def _numbers_in(text: str) -> List[str]:
    return [m.group(0) for m in _NUMBER.finditer(text)]


def _candidates(question: str, rows: Sequence[Sequence]) -> Set[float]:
    """Every number the summary is allowed to mention."""
    found: Set[float] = set()
    for tok in _numbers_in(question):
        found.add(float(tok.replace(",", "")))
    found.add(float(len(rows)))
    for row in rows:
        for cell in row:
            if isinstance(cell, bool) or cell is None:
                continue
            if isinstance(cell, (int, float, Decimal)):
                found.add(float(cell))
            elif isinstance(cell, (date, datetime)):
                found.update({float(cell.year), float(cell.month), float(cell.day)})
            else:  # strings such as '2017-11' or 'SP'
                for tok in _numbers_in(str(cell)):
                    found.add(abs(float(tok.replace(",", ""))))
    return found


def _matches(value: float, decimals: int, candidates: Set[float]) -> bool:
    for c in candidates:
        for scale in (1.0, 1e3, 1e6, 1e9):  # "1.2 million" for 1233131.72
            if abs(round(abs(c) / scale, decimals) - abs(value)) < 1e-9:
                return True
    return False


def ungrounded_numbers(summary: str, question: str, columns: Sequence[str], rows: Sequence[Sequence]) -> List[str]:
    """Numbers in `summary` that cannot be traced to the result, question or row count."""
    candidates = _candidates(question, rows)
    bad = []
    for tok in _numbers_in(summary):
        clean = tok.replace(",", "")
        decimals = len(clean.split(".")[1]) if "." in clean else 0
        value = float(clean)
        if abs(value) <= len(rows) and value == int(value):
            continue  # "top 3", "5 states": counting rows or ranks
        if not _matches(value, decimals, candidates):
            bad.append(tok)
    return bad
