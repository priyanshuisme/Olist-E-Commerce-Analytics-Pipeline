from datetime import date
from decimal import Decimal

from src.ai.compare import compare_results, guess_failure_reason, summarize_eval
from src.ai.grounding import ungrounded_numbers


def cmp(exp_cols, exp_rows, act_cols, act_rows):
    return compare_results(exp_cols, exp_rows, act_cols, act_rows)


# --- values, not column names ------------------------------------------------
def test_column_names_do_not_matter():
    assert cmp(["total_revenue"], [(10.5,)], ["rev"], [(10.5,)]).match


def test_row_order_does_not_matter():
    assert cmp(["s", "n"], [("SP", 1), ("RJ", 2)], ["a", "b"], [("RJ", 2), ("SP", 1)]).match


def test_column_order_does_not_matter():
    assert cmp(["s", "n"], [("SP", 1), ("RJ", 2)], ["n", "s"], [(1, "SP"), (2, "RJ")]).match


def test_extra_columns_are_allowed_and_counted():
    r = cmp(["s"], [("SP",)], ["s", "extra"], [("SP", 99)])
    assert r.match and r.extra_columns == 1


# --- numeric tolerance and types -----------------------------------------------
def test_decimal_int_and_float_compare_by_value():
    assert cmp(["x"], [(Decimal("13221498.11"),)], ["y"], [(13221498.11,)]).match
    assert cmp(["x"], [(5,)], ["y"], [(Decimal("5.00"),)]).match


def test_small_rounding_is_tolerated_but_real_differences_are_not():
    assert cmp(["x"], [(Decimal("6.77"),)], ["y"], [(6.78,)]).match
    assert cmp(["x"], [(Decimal("13221498.11"),)], ["y"], [(13221498,)]).match
    assert not cmp(["x"], [(Decimal("6.77"),)], ["y"], [(6.8,)]).match
    assert not cmp(["x"], [(100,)], ["y"], [(101,)]).match


def test_strings_are_case_and_whitespace_insensitive():
    assert cmp(["s"], [("SP",)], ["s"], [(" sp ",)]).match


def test_dates_compare_as_iso_strings():
    assert cmp(["d"], [(date(2017, 11, 24),)], ["d"], [("2017-11-24",)]).match


def test_null_only_matches_null():
    assert cmp(["x"], [(None,)], ["y"], [(None,)]).match
    assert not cmp(["x"], [(None,)], ["y"], [(0,)]).match
    assert not cmp(["x"], [(0,)], ["y"], [(None,)]).match


# --- real mismatches ------------------------------------------------------------
def test_different_row_count_fails_with_a_reason():
    r = cmp(["s"], [("SP",), ("RJ",)], ["s"], [("SP",)])
    assert not r.match and "row count" in r.reason


def test_too_few_columns_fails():
    r = cmp(["a", "b"], [(1, 2)], ["a"], [(1,)])
    assert not r.match and "fewer columns" in r.reason


def test_wrong_values_fail():
    assert not cmp(["s"], [("SP",)], ["s"], [("RJ",)]).match


def test_values_right_but_paired_wrongly_fails():
    r = cmp(["s", "n"], [("SP", 1), ("RJ", 2)], ["s", "n"], [("SP", 2), ("RJ", 1)])
    assert not r.match and "line up" in r.reason


def test_duplicate_rows_are_counted_not_collapsed():
    assert not cmp(["x"], [(1,), (1,), (2,)], ["x"], [(1,), (2,), (2,)]).match
    assert cmp(["x"], [(1,), (1,), (2,)], ["x"], [(2,), (1,), (1,)]).match


def test_both_empty_matches():
    assert cmp(["x"], [], ["y"], []).match


# --- eval summary -------------------------------------------------------------------
def entry(diff, correct, status="ok", retried=False, rej=0):
    return {"difficulty": diff, "correct": correct, "status": status, "retried": retried, "guard_rejections": rej}


def test_summarize_eval_reports_accuracy_by_difficulty_and_counters():
    s = summarize_eval([
        entry("easy", True), entry("easy", True), entry("hard", False, retried=True),
        entry("hard", True), entry("tricky", False, status="rejected", rej=2),
    ])
    assert s["overall"] == {"correct": 3, "total": 5, "accuracy": 0.6}
    assert s["by_difficulty"]["easy"]["accuracy"] == 1.0 and s["by_difficulty"]["hard"]["accuracy"] == 0.5
    assert s["guard_rejections"] == 2 and s["questions_with_a_guard_rejection"] == 1
    assert s["retries_used"] == 1 and s["status_counts"] == {"ok": 4, "rejected": 1}


def test_summarize_eval_handles_no_entries():
    assert summarize_eval([])["overall"]["accuracy"] is None


# --- failure reasons ---------------------------------------------------------------
def test_failure_reason_guesses():
    ref = "SELECT COUNT(DISTINCT order_id) FROM order_details WHERE order_status = 'delivered'"
    assert "delivered" in guess_failure_reason("ok", None, "SELECT COUNT(DISTINCT order_id) FROM order_details", ref, "")
    assert "guard" in guess_failure_reason("rejected", "bad", None, ref, "")
    assert "customer_unique_id" in guess_failure_reason(
        "ok", None, "SELECT customer_id FROM order_details WHERE order_status='delivered'",
        "SELECT customer_unique_id FROM order_details", "")
    assert "NULL" in guess_failure_reason("ok", None, "SELECT AVG(delivery_days) FROM order_details",
                                         "SELECT AVG(delivery_days) FROM order_details WHERE delivery_days IS NOT NULL", "")


# --- grounding of summaries -----------------------------------------------------------
def test_grounding_accepts_numbers_from_the_result_with_rounding_and_scaling():
    rows = [("SP", Decimal("5067633.16"), 41375)]
    cols = ["state", "revenue", "orders"]
    assert ungrounded_numbers("SP leads with 5,067,633.16 from 41,375 orders.", "top state?", cols, rows) == []
    assert ungrounded_numbers("SP made about 5.07 million.", "top state?", cols, rows) == []


def test_grounding_flags_invented_numbers():
    bad = ungrounded_numbers("SP made 9,999,999 in revenue.", "top state?", ["s", "r"], [("SP", 5067633.16)])
    assert bad == ["9,999,999"]


def test_grounding_allows_counts_of_rows_and_numbers_from_the_question():
    rows = [("a", 1.5), ("b", 2.5), ("c", 3.5)]
    assert ungrounded_numbers("The top 3 categories in 2017 are listed.", "top 3 in 2017?", ["c", "v"], rows) == []
