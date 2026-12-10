"""Test doubles for the AI layer. No test in this project makes a real API call."""
from typing import List, Optional

from src.ai.llm_client import LLMError


class FakeLLM:
    """Replays scripted replies in order and records every prompt it was sent.
    A reply that is an Exception instance is raised instead of returned."""

    def __init__(self, replies: List):
        self.replies = list(replies)
        self.prompts: List[str] = []
        self.systems: List[Optional[str]] = []

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        self.prompts.append(prompt)
        self.systems.append(system)
        if not self.replies:
            raise AssertionError("FakeLLM ran out of scripted replies (more calls than expected)")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeExecutor:
    """Records executed SQL. `results` items are (columns, rows) or an Exception to raise."""

    def __init__(self, results: List):
        self.results = list(results)
        self.executed: List[str] = []

    def __call__(self, sql: str):
        self.executed.append(sql)
        out = self.results.pop(0) if self.results else (["x"], [(1,)])
        if isinstance(out, Exception):
            raise out
        return out


ALLOWED = ["order_details", "sales_monthly", "payment_type_mix"]
SCHEMA = "TABLES: order_details(order_id string, price decimal(10,2))"
GOOD_SQL = "SELECT SUM(price) AS revenue FROM order_details WHERE order_status = 'delivered'"
