"""Central configuration: paths, table names and Spark settings."""
import os
import re
from pathlib import Path

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
# OLIST_DATA_DIR lets you point the pipeline at another data folder (used to
# demo data-quality failures on a copy without touching the real data).
DATA_DIR = Path(os.environ.get("OLIST_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
AUDIT_DIR = DATA_DIR / "audit"
DQ_RESULTS_DIR = AUDIT_DIR / "dq_results"  # append-only history of DQ runs
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
LOG_DIR = PROJECT_ROOT / "logs"
ANALYSIS_SQL = PROJECT_ROOT / "sql" / "analysis.sql"  # the analysis queries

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

# --- AI layer (natural-language questions over the gold tables) ---------------
ENV_FILE = PROJECT_ROOT / ".env"  # holds GEMINI_API_KEY (gitignored, never logged)
# Model name is a config value: override with the GEMINI_MODEL environment variable
# or edit it here. Pick one from `python ask.py --list-models`.
# gemini-2.5-flash-lite is listed but refuses new users (HTTP 404), so use the 3.5 lite model.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
AI_MAX_ROWS = 100                 # LIMIT the SQL guard enforces on every query
AI_SUMMARY_MAX_ROWS = 30          # result rows shown to the model for the summary
AI_LLM_MAX_RETRIES = 5            # retries on rate limits / transient errors
AI_LLM_BASE_DELAY_S = 2.0         # backoff: 2s, 4s, 8s, ... (plus jitter)
AI_LLM_MIN_INTERVAL_S = 4.0       # pacing between calls (free tier is ~15 requests/minute)
# Tables the AI may see and query: silver order_details plus the gold tables.
AI_SILVER_TABLES = ["order_details"]
AI_GOLD_TABLES = [
    "sales_daily", "sales_monthly", "delivery_delay_by_category_state",
    "top_customers", "top_sellers", "payment_type_mix",
]
EVAL_DIR = PROJECT_ROOT / "eval"
EVAL_RESULTS_DIR = EVAL_DIR / "results"


# --- Data quality ----------------------------------------------------------
def _schema(spec: str) -> dict:
    """'a:string,b:int' -> {'a': 'string', 'b': 'int'} (Spark type strings)."""
    # Split on commas that are not inside parentheses, so decimal(10,2) survives.
    return dict(pair.split(":", 1) for pair in re.split(r",(?![^(]*\))", spec))


def _strings(cols: str) -> dict:
    """Bronze keeps every column as string."""
    return {c: "string" for c in cols.split(",")}


# Freshness: the latest order_purchase_timestamp may be at most this many days
# older than the reference date. The Olist data is a static snapshot that ends
# on 2018-10-17, so the reference is pinned to the end of that export period;
# against today's date this check would (correctly) always fail. Set to None to
# measure against the current date, e.g. for a live feed.
FRESHNESS_MAX_AGE_DAYS = 30
FRESHNESS_REFERENCE_DATE = "2018-10-31"

# layer -> table -> primary key ("pk") and extra NOT NULL columns ("required").
TABLE_KEYS = {
    "bronze": {
        "customers": {"pk": ["customer_id"]},
        "order_items": {"pk": ["order_id", "order_item_id"]},
        "order_payments": {"pk": ["order_id", "payment_sequential"]},
        "order_reviews": {"pk": ["review_id", "order_id"]},  # review_id alone repeats in the source
        "orders": {"pk": ["order_id"]},
        "products": {"pk": ["product_id"]},
        "sellers": {"pk": ["seller_id"]},
        "category_translation": {"pk": ["product_category_name"]},
    },
    "silver": {
        "customers": {"pk": ["customer_id"]},
        "geolocation": {"pk": ["geolocation_zip_code_prefix"]},
        "order_items": {"pk": ["order_id", "order_item_id"], "required": ["product_id"]},
        "order_payments": {"pk": ["order_id", "payment_sequential"]},
        "order_reviews": {"pk": ["review_id", "order_id"]},
        "orders": {"pk": ["order_id"], "required": ["customer_id"]},
        "products": {"pk": ["product_id"]},
        "sellers": {"pk": ["seller_id"]},
        "order_details": {"pk": ["order_id", "order_item_id"], "required": ["customer_unique_id"]},
    },
    "gold": {
        "sales_daily": {"pk": ["order_date"]},
        "sales_monthly": {"pk": ["order_month"]},
        "delivery_delay_by_category_state": {"pk": ["product_category_name_english", "customer_state"]},
        "top_customers": {"pk": ["customer_unique_id"]},
        "top_sellers": {"pk": ["seller_id"]},
        "payment_type_mix": {"pk": ["payment_type"]},
    },
}

# Child column must exist in the parent table (checked on silver).
REFERENTIAL_RULES = [
    ("order_items", "order_id", "orders", "order_id"),
    ("order_items", "product_id", "products", "product_id"),
    ("order_items", "seller_id", "sellers", "seller_id"),
    ("orders", "customer_id", "customers", "customer_id"),
    ("order_payments", "order_id", "orders", "order_id"),
    ("order_reviews", "order_id", "orders", "order_id"),
]

# Why silver may legitimately have fewer rows than bronze, beyond the generic
# "NULL keys and duplicates removed" explanation.
RECON_NOTES = {
    "geolocation": "geolocation is collapsed to one centroid row per zip prefix (many source points share a prefix)",
}

EXPECTED_SCHEMAS = {
    "bronze": {
        "category_translation": _strings("product_category_name,product_category_name_english"),
        "customers": _strings("customer_id,customer_unique_id,customer_zip_code_prefix,customer_city,customer_state"),
        "geolocation": _strings("geolocation_zip_code_prefix,geolocation_lat,geolocation_lng,geolocation_city,geolocation_state"),
        "order_items": _strings("order_id,order_item_id,product_id,seller_id,shipping_limit_date,price,freight_value"),
        "order_payments": _strings("order_id,payment_sequential,payment_type,payment_installments,payment_value"),
        "order_reviews": _strings("review_id,order_id,review_score,review_comment_title,review_comment_message,review_creation_date,review_answer_timestamp"),
        "orders": _strings("order_id,customer_id,order_status,order_purchase_timestamp,order_approved_at,order_delivered_carrier_date,order_delivered_customer_date,order_estimated_delivery_date"),
        # note the source's own misspelling "lenght"; bronze keeps it, silver fixes it
        "products": _strings("product_id,product_category_name,product_name_lenght,product_description_lenght,product_photos_qty,product_weight_g,product_length_cm,product_height_cm,product_width_cm"),
        "sellers": _strings("seller_id,seller_zip_code_prefix,seller_city,seller_state"),
    },
    "silver": {
        "customers": _schema("customer_id:string,customer_unique_id:string,customer_zip_code_prefix:string,customer_city:string,customer_state:string"),
        "geolocation": _schema("geolocation_zip_code_prefix:string,geolocation_lat:double,geolocation_lng:double,geolocation_city:string,geolocation_state:string"),
        "order_details": _schema("order_id:string,product_id:string,customer_id:string,order_status:string,order_purchase_timestamp:timestamp,order_approved_at:timestamp,order_delivered_carrier_date:timestamp,order_delivered_customer_date:timestamp,order_estimated_delivery_date:timestamp,customer_unique_id:string,customer_city:string,customer_state:string,order_item_id:int,seller_id:string,shipping_limit_date:timestamp,price:decimal(10,2),freight_value:decimal(10,2),product_category_name:string,product_category_name_english:string,product_weight_g:double,order_payment_value:decimal(20,2),order_max_installments:int,order_payment_count:bigint,main_payment_type:string,delivery_days:int,delivery_delay_days:int,is_late:boolean"),
        "order_items": _schema("order_id:string,order_item_id:int,product_id:string,seller_id:string,shipping_limit_date:timestamp,price:decimal(10,2),freight_value:decimal(10,2)"),
        "order_payments": _schema("order_id:string,payment_sequential:int,payment_type:string,payment_installments:int,payment_value:decimal(10,2)"),
        "order_reviews": _schema("review_id:string,order_id:string,review_score:int,review_comment_title:string,review_comment_message:string,review_creation_date:timestamp,review_answer_timestamp:timestamp"),
        "orders": _schema("order_id:string,customer_id:string,order_status:string,order_purchase_timestamp:timestamp,order_approved_at:timestamp,order_delivered_carrier_date:timestamp,order_delivered_customer_date:timestamp,order_estimated_delivery_date:timestamp"),
        "products": _schema("product_category_name:string,product_id:string,product_name_length:int,product_description_length:int,product_photos_qty:int,product_weight_g:double,product_length_cm:double,product_height_cm:double,product_width_cm:double,product_category_name_english:string"),
        "sellers": _schema("seller_id:string,seller_zip_code_prefix:string,seller_city:string,seller_state:string"),
    },
    "gold": {
        "delivery_delay_by_category_state": _schema("product_category_name_english:string,customer_state:string,orders:bigint,avg_delivery_days:double,avg_delay_days:double,pct_late:double"),
        "payment_type_mix": _schema("payment_type:string,payments:bigint,total_value:decimal(21,2),pct_of_payments:double,pct_of_value:decimal(28,2)"),
        "sales_daily": _schema("order_date:date,orders:bigint,items_sold:bigint,revenue:decimal(21,2),freight:decimal(21,2),avg_order_value:decimal(22,2)"),
        "sales_monthly": _schema("order_month:string,orders:bigint,items_sold:bigint,revenue:decimal(21,2),freight:decimal(21,2),avg_order_value:decimal(22,2)"),
        "top_customers": _schema("customer_unique_id:string,revenue:decimal(21,2),orders:bigint,items_sold:bigint,rank:int"),
        "top_sellers": _schema("seller_id:string,revenue:decimal(21,2),orders:bigint,items_sold:bigint,rank:int"),
    },
}


def ensure_dirs() -> None:
    """Create output directories (data/ is gitignored so they may not exist)."""
    for d in (BRONZE_DIR, SILVER_DIR, GOLD_DIR, AUDIT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
