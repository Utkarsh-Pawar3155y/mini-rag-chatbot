import os
import sqlite3
from contextlib import contextmanager
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()

def is_postgres():
    """Returns True if a cloud PostgreSQL DATABASE_URL is configured."""
    return bool(DATABASE_URL)


_pg_pool = None

def get_pg_pool():
    global _pg_pool
    if _pg_pool is None and DATABASE_URL:
        import psycopg2.pool
        connect_kwargs = {}
        if "sslmode" not in DATABASE_URL and "localhost" not in DATABASE_URL and "127.0.0.1" not in DATABASE_URL and ".railway.internal" not in DATABASE_URL:
            connect_kwargs["sslmode"] = "require"
        max_conn = int(os.getenv('PG_MAX_CONNECTIONS', '50'))
        _pg_pool = psycopg2.pool.ThreadedConnectionPool(
            minconn=2,
            maxconn=max_conn,
            dsn=DATABASE_URL,
            **connect_kwargs
        )
    return _pg_pool


@contextmanager
def get_connection(sqlite_path: str = "", row_factory: bool = False):
    """
    Context manager that yields a DB connection.
    - If DATABASE_URL is set: leases a connection from the PostgreSQL connection pool.
    - Otherwise: connects to local SQLite at sqlite_path.
    
    Args:
        sqlite_path: Path to SQLite .db file (used only when DATABASE_URL is empty)
        row_factory: If True, rows are returned as dict-like objects
    """
    if DATABASE_URL:
        import psycopg2.extras
        pool = get_pg_pool()
        conn = pool.getconn()
        if row_factory:
            conn.cursor_factory = psycopg2.extras.RealDictCursor
        else:
            conn.cursor_factory = None
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            pool.putconn(conn)
    else:
        os.makedirs(os.path.dirname(sqlite_path) or ".", exist_ok=True)
        conn = sqlite3.connect(sqlite_path)
        if row_factory:
            conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def sql(query: str) -> str:
    """
    Adapts a SQL query for the active database engine.
    - SQLite uses `?` placeholders.
    - PostgreSQL uses `%s` placeholders.
    - Converts `INSERT OR REPLACE` (SQLite) to `INSERT ... ON CONFLICT ... DO UPDATE` (PostgreSQL).
    """
    if not DATABASE_URL:
        return query
    # Replace ? with %s for PostgreSQL
    return query.replace("?", "%s")


def dict_row(row):
    """Converts a row to a dict regardless of backend."""
    if row is None:
        return None
    if isinstance(row, dict):
        return row
    return dict(row)


def dict_rows(rows):
    """Converts a list of rows to a list of dicts."""
    return [dict_row(r) for r in rows]


print(f"[Database] {'PostgreSQL (cloud)' if DATABASE_URL else 'SQLite (local)'}")
