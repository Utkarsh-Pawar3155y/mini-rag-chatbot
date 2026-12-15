"""
migrate_sqlite_to_postgres.py
------------------------------
One-time script to copy all data from local SQLite databases to a
cloud PostgreSQL database.

Usage:
    1. Set DATABASE_URL in .env (e.g. postgresql://user:pass@host:5432/dbname)
    2. Run:  python migrate_sqlite_to_postgres.py

This script reads from local SQLite files and writes to PostgreSQL.
It is safe to run multiple times — it skips records that already exist.
"""

import os
import sys
import sqlite3
import json
from dotenv import load_dotenv

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BACKEND_DIR, "data")


def main():
    if not DATABASE_URL:
        print("ERROR: DATABASE_URL is not set in .env — nothing to migrate to.")
        sys.exit(1)

    import psycopg2
    import psycopg2.extras

    print(f"[Source]  Local SQLite databases in: {DATA_DIR}")
    print(f"[Dest]    PostgreSQL: {DATABASE_URL.split('@')[-1] if '@' in DATABASE_URL else '(configured)'}")

    # Connect to PostgreSQL
    try:
        connect_kwargs = {}
        if "sslmode" not in DATABASE_URL and "localhost" not in DATABASE_URL and "127.0.0.1" not in DATABASE_URL:
            connect_kwargs["sslmode"] = "require"
        pg_conn = psycopg2.connect(DATABASE_URL, **connect_kwargs)
        pg_conn.autocommit = False
        print("[OK]      PostgreSQL connection successful!\n")
    except Exception as e:
        print(f"ERROR: Cannot connect to PostgreSQL — {e}")
        sys.exit(1)

    pg_cur = pg_conn.cursor()

    # ────────────────────────────────────────────────────────
    # 1. CREATE TABLES (if not exist)
    # ────────────────────────────────────────────────────────
    print("--- Creating tables (if not exist) ---")

    pg_cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            hashed_password TEXT NOT NULL,
            role TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    pg_cur.execute("""
        CREATE TABLE IF NOT EXISTS hr_requests (
            request_id TEXT PRIMARY KEY,
            employee_id TEXT NOT NULL,
            employee_username TEXT NOT NULL,
            question TEXT NOT NULL,
            search_query TEXT,
            retrieved_context TEXT,
            sources TEXT,
            status TEXT NOT NULL DEFAULT 'Pending',
            hr_response TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            resolved_at TEXT
        )
    """)

    pg_cur.execute("""
        CREATE TABLE IF NOT EXISTS hr_knowledge (
            knowledge_id TEXT PRIMARY KEY,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            source_request_id TEXT,
            source_document_id TEXT,
            source_document_version INTEGER,
            created_by_hr_id TEXT NOT NULL,
            created_by_username TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'approved',
            knowledge_type TEXT NOT NULL DEFAULT 'general_policy'
        )
    """)

    pg_cur.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            document_name TEXT NOT NULL,
            version INTEGER NOT NULL DEFAULT 1,
            uploaded_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            number_of_chunks INTEGER NOT NULL DEFAULT 0,
            file_path TEXT NOT NULL
        )
    """)

    pg_conn.commit()
    print("  ✅ All 4 tables created/verified.\n")

    # ────────────────────────────────────────────────────────
    # 2. MIGRATE DATA
    # ────────────────────────────────────────────────────────

    migrations = [
        {
            "name": "users",
            "sqlite_file": os.path.join(DATA_DIR, "users.db"),
            "table": "users",
            "columns": ["id", "username", "hashed_password", "role", "created_at"],
            "conflict_col": "id",
        },
        {
            "name": "hr_requests",
            "sqlite_file": os.path.join(DATA_DIR, "hr_requests.db"),
            "table": "hr_requests",
            "columns": [
                "request_id", "employee_id", "employee_username", "question",
                "search_query", "retrieved_context", "sources", "status",
                "hr_response", "created_at", "updated_at", "resolved_at",
            ],
            "conflict_col": "request_id",
        },
        {
            "name": "hr_knowledge",
            "sqlite_file": os.path.join(DATA_DIR, "hr_knowledge.db"),
            "table": "hr_knowledge",
            "columns": [
                "knowledge_id", "question", "answer", "source_request_id",
                "source_document_id", "source_document_version",
                "created_by_hr_id", "created_by_username",
                "created_at", "updated_at", "status", "knowledge_type",
            ],
            "conflict_col": "knowledge_id",
        },
        {
            "name": "documents",
            "sqlite_file": os.path.join(DATA_DIR, "document_registry.db"),
            "table": "documents",
            "columns": [
                "document_id", "document_name", "version", "uploaded_at",
                "status", "number_of_chunks", "file_path",
            ],
            "conflict_col": "document_id",
        },
    ]

    for m in migrations:
        table = m["table"]
        sqlite_file = m["sqlite_file"]
        columns = m["columns"]
        conflict_col = m["conflict_col"]

        print(f"--- Migrating: {m['name']} ---")

        if not os.path.exists(sqlite_file):
            print(f"  [SKIP] SQLite file not found: {sqlite_file}\n")
            continue

        # Read from SQLite
        sq_conn = sqlite3.connect(sqlite_file)
        sq_conn.row_factory = sqlite3.Row
        sq_cur = sq_conn.cursor()

        try:
            sq_cur.execute(f"SELECT * FROM {table}")
        except sqlite3.OperationalError:
            print(f"  [SKIP] Table '{table}' does not exist in {sqlite_file}\n")
            sq_conn.close()
            continue

        rows = sq_cur.fetchall()
        local_count = len(rows)
        print(f"  Local items: {local_count}")

        if local_count == 0:
            print(f"  [SKIP] No data to migrate.\n")
            sq_conn.close()
            continue

        # Check existing count on PostgreSQL
        pg_cur.execute(f"SELECT COUNT(*) FROM {table}")
        existing_count = pg_cur.fetchone()[0]
        print(f"  Remote items (before): {existing_count}")

        # Build INSERT ... ON CONFLICT DO NOTHING (catches any unique constraint, e.g. id or username)
        col_names = ", ".join(columns)
        placeholders = ", ".join(["%s"] * len(columns))
        insert_sql = f"""
            INSERT INTO {table} ({col_names})
            VALUES ({placeholders})
            ON CONFLICT DO NOTHING
        """

        inserted = 0
        for row in rows:
            row_dict = dict(row)
            values = tuple(row_dict.get(c) for c in columns)
            pg_cur.execute(insert_sql, values)
            if pg_cur.rowcount > 0:
                inserted += 1

        pg_conn.commit()

        pg_cur.execute(f"SELECT COUNT(*) FROM {table}")
        final_count = pg_cur.fetchone()[0]
        print(f"  New items inserted: {inserted}")
        print(f"  Remote items (after): {final_count}")
        print(f"  ✅ Migration complete for '{m['name']}'!\n")

        sq_conn.close()

    pg_conn.close()

    print("=" * 50)
    print("🎉 All SQLite databases migrated to PostgreSQL!")
    print("You can now set DATABASE_URL in .env and start the backend.")


if __name__ == "__main__":
    main()
