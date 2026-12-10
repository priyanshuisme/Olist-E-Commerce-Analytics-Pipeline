"""Evaluate the text-to-SQL pipeline against hand-written reference SQL.

    python eval/run_eval.py --label before
    python eval/run_eval.py --label after --ids 3,7,19

For every question in eval/questions.json it runs the real pipeline (real
Gemini calls), runs the reference SQL, and compares the two result sets
(order-insensitive, numeric tolerance, values not column names). Results are
saved to eval/results/ with a timestamp. The reference SQL is never edited to
make a run pass.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.ai import compare, schema_context  # noqa: E402
from src.ai.factory import build_text_to_sql  # noqa: E402
from src.logging_setup import setup_logging  # noqa: E402
from src.spark_session import get_spark  # noqa: E402


def preview(columns, rows, n=5):
    return {"columns": list(columns), "rows": [[None if v is None else str(v) for v in r] for r in rows[:n]], "row_count": len(rows)}


def evaluate(t2s, spark, questions):
    entries = []
    for q in questions:
        res = t2s.ask(q["question"], summarize=False)  # the summary is not part of correctness
        expected_df = spark.sql(q["reference_sql"])
        expected_cols, expected_rows = expected_df.columns, [tuple(r) for r in expected_df.collect()]
        correct, why = False, ""
        if res.status == "ok":
            cmp = compare.compare_results(expected_cols, expected_rows, res.columns, res.rows)
            correct, why = cmp.match, cmp.reason
        failure = None if correct else compare.guess_failure_reason(res.status, res.error, res.sql, q["reference_sql"], why)
        entries.append({
            "id": q["id"], "difficulty": q["difficulty"], "question": q["question"], "correct": correct,
            "status": res.status, "retried": res.retried, "guard_rejections": res.guard_rejections,
            "attempts": res.attempts, "latency_s": res.latency_s, "error": res.error,
            "generated_sql": res.sql, "all_generated_sql": res.generated_sqls, "reference_sql": q["reference_sql"],
            "expected": preview(expected_cols, expected_rows), "actual": preview(res.columns, res.rows),
            "compare_reason": why, "failure_reason": failure,
        })
        print(f"  [{'PASS' if correct else 'FAIL'}] Q{q['id']:>2} ({q['difficulty']}) {q['question']}", flush=True)
    return entries


def print_report(summary, entries):
    o = summary["overall"]
    print(f"\nOverall accuracy: {o['correct']}/{o['total']} = {o['accuracy']:.0%}")
    for level, s in summary["by_difficulty"].items():
        print(f"  {level:<7} {s['correct']}/{s['total']}  ({s['accuracy']:.0%})")
    print(f"Guard rejections: {summary['guard_rejections']} (in {summary['questions_with_a_guard_rejection']} questions)")
    print(f"Retries used (error fed back once): {summary['retries_used']}")
    print(f"Statuses: {summary['status_counts']}")
    failures = [e for e in entries if not e["correct"]]
    if failures:
        print(f"\nFAILURES ({len(failures)})")
    for e in failures:
        print(f"\nQ{e['id']} [{e['difficulty']}] {e['question']}")
        print(f"  generated SQL: {e['generated_sql'] or e['all_generated_sql'][-1:]}")
        print(f"  expected: {e['expected']['rows']}  (cols {e['expected']['columns']})")
        print(f"  actual:   {e['actual']['rows']}  (cols {e['actual']['columns']})")
        print(f"  likely reason: {e['failure_reason']}  | detail: {e['compare_reason'] or e['error']}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Evaluate text-to-SQL accuracy")
    p.add_argument("--label", default="run", help="name for this run, e.g. before / after")
    p.add_argument("--ids", help="comma separated question ids to run (default: all)")
    p.add_argument("--model", help="override the model from config")
    args = p.parse_args(argv)

    setup_logging(console_level="WARNING")
    questions = json.loads((config.EVAL_DIR / "questions.json").read_text())
    if args.ids:
        wanted = {int(i) for i in args.ids.split(",")}
        questions = [q for q in questions if q["id"] in wanted]

    spark = get_spark("olist-eval")
    spark.sparkContext.setLogLevel("ERROR")
    try:
        t2s, schema = build_text_to_sql(spark, args.model)
        model = args.model or config.GEMINI_MODEL
        print(f"Running {len(questions)} questions with model {model} ...")
        entries = evaluate(t2s, spark, questions)
    finally:
        spark.stop()

    summary = compare.summarize_eval(entries)
    print_report(summary, entries)

    config.EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = config.EVAL_RESULTS_DIR / f"eval_{args.label}_{stamp}.json"
    prompt_id = hashlib.sha256((schema_context.SYSTEM_INSTRUCTIONS + schema).encode()).hexdigest()[:10]
    out.write_text(json.dumps({"label": args.label, "timestamp": stamp, "model": model, "prompt_fingerprint": prompt_id,
                               "summary": summary, "results": entries}, indent=2, default=str))
    print(f"\nSaved {out.relative_to(config.PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
