"""SparkSession factory."""
from pyspark.sql import SparkSession

import config


def get_spark(app_name: str = config.SPARK_APP_NAME) -> SparkSession:
    """Build a local SparkSession tuned for a small (~250 MB) dataset."""
    spark = (
        SparkSession.builder.appName(app_name)
        .master(config.SPARK_MASTER)
        # Fewer shuffle partitions: 200 tiny tasks would be slower than 8.
        .config("spark.sql.shuffle.partitions", config.SPARK_SHUFFLE_PARTITIONS)
        # UTC so timestamp parsing is not affected by the machine's timezone.
        .config("spark.sql.session.timeZone", config.SPARK_SESSION_TZ)
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark
