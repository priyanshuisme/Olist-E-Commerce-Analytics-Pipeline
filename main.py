"""Run the Olist pipeline: bronze -> silver -> gold.

Usage:
    python main.py                 # all layers
    python main.py --layer silver  # one layer (needs the previous layer's output)
"""
import argparse
import logging
import sys
import time

import config
from src.bronze import ingest_all
from src.gold import run_gold
from src.logging_setup import setup_logging
from src.silver import run_silver
from src.spark_session import get_spark

log = logging.getLogger("main")

LAYERS = {"bronze": ingest_all, "silver": run_silver, "gold": run_gold}


def main() -> int:
    parser = argparse.ArgumentParser(description="Olist PySpark pipeline")
    parser.add_argument("--layer", choices=["all", *LAYERS], default="all")
    args = parser.parse_args()

    setup_logging()
    config.ensure_dirs()
    selected = list(LAYERS) if args.layer == "all" else [args.layer]

    spark = get_spark()
    start = time.time()
    try:
        for name in selected:
            t0 = time.time()
            LAYERS[name](spark)  # each layer reads the previous layer's Parquet
            log.info("layer %s finished in %.1fs", name, time.time() - t0)
        log.info("pipeline finished in %.1fs", time.time() - start)
        return 0
    except Exception:
        log.exception("pipeline failed")
        return 1
    finally:
        spark.stop()  # always release the JVM, even on failure


if __name__ == "__main__":
    sys.exit(main())
