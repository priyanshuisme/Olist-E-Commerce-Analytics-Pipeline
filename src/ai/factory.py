"""Builds the real TextToSql stack (Spark views + schema + Gemini client) in one place,
shared by ask.py and the eval scripts."""
from typing import Optional, Tuple

import config
from src import io_utils
from src.ai import schema_context
from src.ai.llm_client import GeminiClient, load_api_key
from src.ai.text_to_sql import TextToSql, spark_executor


def register_ai_views(spark) -> list:
    """Register ONLY the AI-visible tables (order_details + the gold tables) as temp views.

    Other silver tables are never registered, so even a query that slipped past
    the guard could not read them."""
    names = []
    for base, tables in ((config.SILVER_DIR, config.AI_SILVER_TABLES), (config.GOLD_DIR, config.AI_GOLD_TABLES)):
        for name, df in io_utils.read_tables(spark, base, tables).items():
            df.createOrReplaceTempView(name)
            names.append(name)
    return names


def build_text_to_sql(spark, model: Optional[str] = None, llm=None) -> Tuple[TextToSql, str]:
    """Return (TextToSql, schema_context). Pass `llm` to inject a fake model."""
    names = register_ai_views(spark)
    schema = schema_context.build_schema_context(schema_context.describe_views(spark, names))
    if llm is None:
        llm = GeminiClient(load_api_key(), model or config.GEMINI_MODEL)
    return TextToSql(llm, spark_executor(spark), schema, names), schema
