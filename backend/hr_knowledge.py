import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

from db_utils import get_connection, sql, dict_row, dict_rows, is_postgres

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "hr_knowledge.db")


def get_db_connection():
    """Legacy helper — returns a context-managed connection."""
    return get_connection(sqlite_path=DB_PATH, row_factory=True)


def init_knowledge_db():
    """Initializes the SQLite database table for approved HR knowledge."""
    with get_connection(sqlite_path=DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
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
            """
        )
        conn.commit()


def create_knowledge_item(
    question: str,
    answer: str,
    created_by_hr_id: str,
    created_by_username: str,
    source_request_id: Optional[str] = None,
    source_document_id: Optional[str] = None,
    source_document_version: Optional[int] = None,
    status: str = "approved",
    knowledge_type: str = "general_policy",
) -> Dict[str, Any]:
    """Inserts a new HR knowledge entry and returns its dictionary."""
    knowledge_id = f"know_{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()

    with get_connection(sqlite_path=DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("""
            INSERT INTO hr_knowledge (
                knowledge_id,
                question,
                answer,
                source_request_id,
                source_document_id,
                source_document_version,
                created_by_hr_id,
                created_by_username,
                created_at,
                updated_at,
                status,
                knowledge_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """),
            (
                knowledge_id,
                question.strip(),
                answer.strip(),
                source_request_id,
                source_document_id,
                source_document_version,
                created_by_hr_id,
                created_by_username,
                now,
                now,
                status,
                knowledge_type,
            ),
        )
        conn.commit()

    return get_knowledge_by_id(knowledge_id)


def get_knowledge_by_id(knowledge_id: str) -> Optional[Dict[str, Any]]:
    """Fetches a specific knowledge item by its unique ID."""
    with get_connection(sqlite_path=DB_PATH, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("SELECT * FROM hr_knowledge WHERE knowledge_id = ?"),
            (knowledge_id,),
        )
        row = cursor.fetchone()
        return dict_row(row) if row else None


def get_all_knowledge(status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves all knowledge items, optionally filtered by status."""
    with get_connection(sqlite_path=DB_PATH, row_factory=True) as conn:
        cursor = conn.cursor()
        if status_filter:
            cursor.execute(
                sql("SELECT * FROM hr_knowledge WHERE status = ? ORDER BY created_at DESC"),
                (status_filter,),
            )
        else:
            cursor.execute("SELECT * FROM hr_knowledge ORDER BY created_at DESC")
        rows = cursor.fetchall()
        return [dict_row(r) for r in rows]


def get_active_approved_knowledge() -> List[Dict[str, Any]]:
    """Retrieves only approved general knowledge items that participate in active retrieval."""
    with get_connection(sqlite_path=DB_PATH, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM hr_knowledge 
            WHERE status = 'approved' 
              AND knowledge_type IN ('general_policy', 'general_hr_information')
            ORDER BY created_at DESC
            """
        )
        rows = cursor.fetchall()
        return [dict_row(r) for r in rows]


def set_knowledge_status(knowledge_id: str, new_status: str) -> Optional[Dict[str, Any]]:
    """Updates the status of a knowledge item (e.g. approved, pending_review, inactive)."""
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(sqlite_path=DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("""
            UPDATE hr_knowledge
            SET status = ?, updated_at = ?
            WHERE knowledge_id = ?
            """),
            (new_status, now, knowledge_id),
        )
        conn.commit()
    return get_knowledge_by_id(knowledge_id)


def update_knowledge_item(
    knowledge_id: str,
    question: Optional[str] = None,
    answer: Optional[str] = None,
    status: Optional[str] = None,
    knowledge_type: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Updates fields of an existing knowledge item."""
    existing = get_knowledge_by_id(knowledge_id)
    if not existing:
        return None

    updated_question = question.strip() if question else existing["question"]
    updated_answer = answer.strip() if answer else existing["answer"]
    updated_status = status if status else existing["status"]
    updated_type = knowledge_type if knowledge_type else existing["knowledge_type"]
    now = datetime.now(timezone.utc).isoformat()

    with get_connection(sqlite_path=DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("""
            UPDATE hr_knowledge
            SET question = ?, answer = ?, status = ?, knowledge_type = ?, updated_at = ?
            WHERE knowledge_id = ?
            """),
            (
                updated_question,
                updated_answer,
                updated_status,
                updated_type,
                now,
                knowledge_id,
            ),
        )
        conn.commit()

    return get_knowledge_by_id(knowledge_id)


def mark_knowledge_pending_review_by_doc_id(source_document_id: str) -> List[str]:
    """Marks all knowledge items linked to a deactivated/replaced policy doc as pending_review."""
    now = datetime.now(timezone.utc).isoformat()
    affected_ids = []
    with get_connection(sqlite_path=DB_PATH, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("SELECT knowledge_id FROM hr_knowledge WHERE source_document_id = ? AND status = 'approved'"),
            (source_document_id,),
        )
        rows = cursor.fetchall()
        affected_ids = [dict_row(r)["knowledge_id"] for r in rows]

        if affected_ids:
            cursor.execute(
                sql("""
                UPDATE hr_knowledge
                SET status = 'pending_review', updated_at = ?
                WHERE source_document_id = ? AND status = 'approved'
                """),
                (now, source_document_id),
            )
            conn.commit()

    return affected_ids
