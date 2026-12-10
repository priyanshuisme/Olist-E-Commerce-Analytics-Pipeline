"""Ask a question about the Olist data in plain English.

    python ask.py "which state has the most late deliveries?"
    python ask.py "total revenue by month in 2017" --sql-only
    python ask.py --list-models            # models your key can use

Needs GEMINI_API_KEY in .env (see .env.example) and the gold tables (python main.py).
"""
import argparse
import sys

import config
from src.logging_setup import setup_logging


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Natural-language questions over the Olist gold tables")
    p.add_argument("question", nargs="?", help="your question, in quotes")
    p.add_argument("--sql-only", action="store_true", help="print the generated (guarded) SQL and do not run it")
    p.add_argument("--list-models", action="store_true", help="list Gemini models available to your key and exit")
    p.add_argument("--model", help=f"override the model (default from config: {config.GEMINI_MODEL})")
    args = p.parse_args(argv)

    setup_logging(console_level="WARNING")  # details go to logs/pipeline.log

    from src.ai.llm_client import LLMError, list_generation_models, load_api_key
    try:
        if args.list_models:
            print("\n".join(list_generation_models(load_api_key())))
            return 0
        if not args.question:
            p.error("a question is required (or use --list-models)")

        load_api_key()  # fail fast with a clear message before starting Spark

        from src.ai.factory import build_text_to_sql
        from src.ai.text_to_sql import format_table
        from src.spark_session import get_spark

        spark = get_spark("olist-ask")
        spark.sparkContext.setLogLevel("ERROR")
        try:
            t2s, _ = build_text_to_sql(spark, args.model)
            res = t2s.generate_sql(args.question) if args.sql_only else t2s.ask(args.question)
        finally:
            spark.stop()
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if res.status == "unanswerable":
        print(res.error)
        return 0
    if res.sql:
        print("SQL:\n" + res.sql + "\n")
    if res.status != "ok":
        print(f"Could not answer: {res.error}" + (" (retried once)" if res.retried else ""), file=sys.stderr)
        return 1
    if not args.sql_only:
        print(format_table(res.columns, res.rows[:50]))
        if res.row_count > 50:
            print(f"({res.row_count} rows, first 50 shown)")
        if res.summary:
            print("\nSummary: " + res.summary)
        for w in res.summary_warnings:
            print(f"warning: {w}")
        print(f"\n({res.row_count} rows, {res.attempts} SQL attempt(s), {res.latency_s}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
