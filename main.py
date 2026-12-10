"""Run the Olist pipeline: bronze -> silver -> gold, with data quality checks
after each layer.

Usage:
    python main.py                     # all layers (+ DQ after each)
    python main.py --layer silver      # one layer (needs the previous layer's output)
    python main.py --fail-on-dq        # exit code 2 if any DQ check fails

Exit codes: 0 ok, 1 pipeline error, 2 data quality failure (with --fail-on-dq).
"""
import argparse
import logging
import sys
import time

import config
from src import dq
from src.logging_setup import setup_logging
from src.pipeline import new_run, run_bronze, run_dq, run_gold, run_silver
from src.spark_session import get_spark

log = logging.getLogger("main")

LAYERS = {"bronze": run_bronze, "silver": run_silver, "gold": run_gold}


def main() -> int:
    parser = argparse.ArgumentParser(description="Olist PySpark pipeline")
    parser.add_argument("--layer", choices=["all", *LAYERS], default="all")
    parser.add_argument(
        "--fail-on-dq", action="store_true",
        help="exit with code 2 if any data quality check FAILs (default: log and continue)",
    )
    args = parser.parse_args()

    setup_logging()
    config.ensure_dirs()
    selected = list(LAYERS) if args.layer == "all" else [args.layer]

    run = new_run()  # one id for every DQ row written by this run
    log.info("run_id=%s", run.run_id)
    results = []

    spark = get_spark()
    start = time.time()
    try:
        for name in selected:
            t0 = time.time()
            LAYERS[name](spark)  # each layer reads the previous layer's Parquet
            log.info("layer %s finished in %.1fs", name, time.time() - t0)
            # Checks always run and are always recorded; they do not stop the
            # next layer. --fail-on-dq decides the exit code at the end.
            results += run_dq(spark, name, run)
        log.info("pipeline finished in %.1fs", time.time() - start)
    except Exception:
        log.exception("pipeline failed")
        return 1
    finally:
        spark.stop()  # always release the JVM, even on failure

    summary, n_fail = dq.summarize(results)
    log.info("=== DATA QUALITY SUMMARY (run %s) ===", run.run_id)
    for line in summary:
        (log.error if line.startswith("DQ FAIL") else log.info)(line)
    if n_fail and args.fail_on_dq:
        log.error("%d data quality check(s) failed; exiting with code 2 (--fail-on-dq)", n_fail)
        return 2
    if n_fail:
        log.warning("%d data quality check(s) failed; use --fail-on-dq to make this fatal", n_fail)
    return 0


if __name__ == "__main__":
    sys.exit(main())
