"""
db/connection.py
----------------
Manages PostgreSQL database connections using psycopg2.

This module provides a single get_connection() function that
returns an open connection using settings from config/settings.py.
"""

import psycopg2
from psycopg2.extensions import connection as PsycopgConnection

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def get_connection() -> PsycopgConnection:
    """
    Open and return a new psycopg2 database connection.

    Returns:
        An open psycopg2 connection object.

    Raises:
        psycopg2.OperationalError: If the database is unreachable or
            credentials are wrong.
    """
    try:
        conn = psycopg2.connect(
            dbname=settings.DB_NAME,
            user=settings.DB_USER,
            password=settings.DB_PASSWORD,
            host=settings.DB_HOST,
            port=settings.DB_PORT,
        )
        logger.debug("Database connection established.")
        return conn
    except psycopg2.OperationalError as e:
        logger.error(f"Failed to connect to database: {e}")
        raise
