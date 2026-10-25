import os
import sqlite3
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any

from db_utils import get_connection, sql, dict_row, dict_rows, is_postgres

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "document_registry.db")


def init_db(db_path: str = DB_PATH):
    """Initializes the SQLite database table for document registry."""
    with get_connection(sqlite_path=db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                document_name TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                uploaded_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                number_of_chunks INTEGER NOT NULL DEFAULT 0,
                file_path TEXT NOT NULL
            )
            """
        )
        conn.commit()


def get_all_documents(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Returns all registered documents."""
    init_db(db_path)
    with get_connection(sqlite_path=db_path, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM documents ORDER BY uploaded_at DESC")
        rows = cursor.fetchall()
        return [dict_row(r) for r in rows]


def get_active_documents(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Returns all active policy documents."""
    init_db(db_path)
    with get_connection(sqlite_path=db_path, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM documents WHERE status = 'active' ORDER BY uploaded_at DESC")
        rows = cursor.fetchall()
        return [dict_row(r) for r in rows]


def get_document(document_id: str, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    """Retrieves a single document by document_id."""
    init_db(db_path)
    with get_connection(sqlite_path=db_path, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute(sql("SELECT * FROM documents WHERE document_id = ?"), (document_id,))
        row = cursor.fetchone()
        return dict_row(row) if row else None


def find_active_documents_by_name(document_name: str, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Finds active documents with matching document_name."""
    init_db(db_path)
    with get_connection(sqlite_path=db_path, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("SELECT * FROM documents WHERE document_name = ? AND status = 'active' ORDER BY version DESC"),
            (document_name,),
        )
        rows = cursor.fetchall()
        return [dict_row(r) for r in rows]


def register_document(
    document_id: str,
    document_name: str,
    version: int,
    number_of_chunks: int,
    file_path: str,
    status: str = "active",
    uploaded_at: Optional[str] = None,
    db_path: str = DB_PATH,
) -> Dict[str, Any]:
    """Registers a new document or updates an existing document record."""
    init_db(db_path)
    if not uploaded_at:
        uploaded_at = datetime.now(timezone.utc).isoformat()

    with get_connection(sqlite_path=db_path) as conn:
        cursor = conn.cursor()
        if is_postgres():
            cursor.execute(
                """
                INSERT INTO documents (
                    document_id, document_name, version, uploaded_at, status, number_of_chunks, file_path
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (document_id) DO UPDATE SET
                    document_name = EXCLUDED.document_name,
                    version = EXCLUDED.version,
                    uploaded_at = EXCLUDED.uploaded_at,
                    status = EXCLUDED.status,
                    number_of_chunks = EXCLUDED.number_of_chunks,
                    file_path = EXCLUDED.file_path
                """,
                (document_id, document_name, version, uploaded_at, status, number_of_chunks, file_path),
            )
        else:
            cursor.execute(
                """
                INSERT OR REPLACE INTO documents (
                    document_id, document_name, version, uploaded_at, status, number_of_chunks, file_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (document_id, document_name, version, uploaded_at, status, number_of_chunks, file_path),
            )
        conn.commit()

    return {
        "document_id": document_id,
        "document_name": document_name,
        "version": version,
        "uploaded_at": uploaded_at,
        "status": status,
        "number_of_chunks": number_of_chunks,
        "file_path": file_path,
    }


def set_document_status(document_id: str, status: str, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    """Updates the status ('active' / 'inactive') of a document."""
    init_db(db_path)
    with get_connection(sqlite_path=db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("UPDATE documents SET status = ? WHERE document_id = ?"),
            (status, document_id),
        )
        conn.commit()

    return get_document(document_id, db_path=db_path)
