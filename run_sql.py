"""CLI for the SQL analysis queries.

    python run_sql.py --list
    python run_sql.py --query 3
    python run_sql.py --query 8 --explain     # compare the unoptimized and optimized versions
    python run_sql.py --all --rows 10
"""
import sys

from src.sql_runner import main

if __name__ == "__main__":
    sys.exit(main())
