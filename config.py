"""Central configuration: paths, table names and Spark settings."""
from pathlib import Path

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
LOG_DIR = PROJECT_ROOT / "logs"

# --- Source files: table name -> CSV filename ------------------------------
RAW_FILES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# Tables whose CSV has multiline quoted text fields (needs multiLine parsing).
MULTILINE_TABLES = {"order_reviews"}

# --- Business rules --------------------------------------------------------
# Only orders with these statuses feed revenue and delivery gold tables.
GOLD_ORDER_STATUSES = ["delivered"]
TOP_N = 100  # rows kept in the top customers / sellers tables

# --- Spark -----------------------------------------------------------------
SPARK_APP_NAME = "olist-pipeline"
SPARK_MASTER = "local[*]"
SPARK_SHUFFLE_PARTITIONS = 8  # small dataset: the default of 200 is wasteful
SPARK_SESSION_TZ = "UTC"

LOG_LEVEL = "INFO"


def ensure_dirs() -> None:
    """Create output directories (data/ is gitignored so they may not exist)."""
    for d in (BRONZE_DIR, SILVER_DIR, GOLD_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
