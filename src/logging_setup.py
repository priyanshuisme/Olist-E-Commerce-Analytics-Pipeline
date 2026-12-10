"""Single place to configure logging for the whole pipeline."""
import logging
import sys

import config


def setup_logging() -> None:
    """Log to console and to logs/pipeline.log with one consistent format."""
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    root = logging.getLogger()
    root.setLevel(config.LOG_LEVEL)
    root.handlers.clear()  # avoid duplicate handlers if called twice

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(fmt))
    root.addHandler(console)

    file_handler = logging.FileHandler(config.LOG_DIR / "pipeline.log")
    file_handler.setFormatter(logging.Formatter(fmt))
    root.addHandler(file_handler)

    # Spark/py4j are chatty at INFO; keep only warnings from them.
    logging.getLogger("py4j").setLevel(logging.WARNING)
