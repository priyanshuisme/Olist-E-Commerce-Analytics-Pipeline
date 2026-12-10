import os
import time

# Python converts naive datetimes using the machine timezone while Spark uses
# its session timezone (UTC). Pin both to UTC so tests don't depend on the host.
os.environ["TZ"] = "UTC"
time.tzset()

import pytest  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402


@pytest.fixture(scope="session")
def spark():
    """Tiny local Spark session shared by all tests."""
    s = (
        SparkSession.builder.master("local[2]")
        .appName("olist-tests")
        .config("spark.sql.shuffle.partitions", 2)
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    yield s
    s.stop()
