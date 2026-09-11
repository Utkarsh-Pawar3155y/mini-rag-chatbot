import os
import sqlite3
import json
import uuid
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

REQUESTS_DB_PATH = os.path.join(os.path.dirname(__file__), "data", "hr_requests.db")


def init_requests_db(db_path: str = REQUESTS_DB_PATH):
    """Initializes the SQLite database table for employee HR requests."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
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
            """
        )
        conn.commit()


def create_hr_request(
    employee_id: str,
    employee_username: str,
    question: str,
    search_query: Optional[str] = None,
    retrieved_context: Optional[str] = None,
    sources: Optional[List[Dict[str, Any]]] = None,
    db_path: str = REQUESTS_DB_PATH,
) -> Dict[str, Any]:
    """Creates a new HR ticket/request for an employee question."""
    init_requests_db(db_path)
    request_id = f"REQ-{uuid.uuid4().hex[:8].upper()}"
    now_iso = datetime.now(timezone.utc).isoformat()
    sources_json = json.dumps(sources or [])

    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO hr_requests (
                request_id, employee_id, employee_username, question, search_query,
                retrieved_context, sources, status, hr_response, created_at, updated_at, resolved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Pending', '', ?, ?, NULL)
            """,
            (
                request_id,
                employee_id,
                employee_username,
                question.strip(),
                search_query or "",
                retrieved_context or "",
                sources_json,
                now_iso,
                now_iso,
            ),
        )
        conn.commit()

    return get_request_by_id(request_id, db_path=db_path)


def get_request_by_id(request_id: str, db_path: str = REQUESTS_DB_PATH) -> Optional[Dict[str, Any]]:
    """Retrieves a single HR request by request_id."""
    init_requests_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM hr_requests WHERE request_id = ?", (request_id,))
        row = cursor.fetchone()
        if not row:
            return None
        data = dict(row)
        try:
            data["sources"] = json.loads(data["sources"]) if data["sources"] else []
        except Exception:
            data["sources"] = []
        return data


def get_requests_for_employee(employee_id: str, db_path: str = REQUESTS_DB_PATH) -> List[Dict[str, Any]]:
    """Retrieves all requests submitted by a specific employee."""
    init_requests_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM hr_requests WHERE employee_id = ? ORDER BY created_at DESC",
            (employee_id,),
        )
        rows = cursor.fetchall()
        results = []
        for row in rows:
            data = dict(row)
            try:
                data["sources"] = json.loads(data["sources"]) if data["sources"] else []
            except Exception:
                data["sources"] = []
            results.append(data)
        return results


def get_all_hr_requests(
    status_filter: Optional[str] = None,
    db_path: str = REQUESTS_DB_PATH
) -> List[Dict[str, Any]]:
    """Retrieves all requests for the HR dashboard queue with optional status filtering."""
    init_requests_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        if status_filter:
            cursor.execute(
                "SELECT * FROM hr_requests WHERE status = ? ORDER BY created_at DESC",
                (status_filter,),
            )
        else:
            cursor.execute("SELECT * FROM hr_requests ORDER BY created_at DESC")
        rows = cursor.fetchall()
        results = []
        for row in rows:
            data = dict(row)
            try:
                data["sources"] = json.loads(data["sources"]) if data["sources"] else []
            except Exception:
                data["sources"] = []
            results.append(data)
        return results


def respond_to_request(
    request_id: str,
    response_text: str,
    new_status: str = "Resolved",
    db_path: str = REQUESTS_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """Updates an HR request with HR's response and changes its status."""
    init_requests_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    resolved_at = now_iso if new_status == "Resolved" else None

    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE hr_requests
            SET hr_response = ?, status = ?, updated_at = ?, resolved_at = ?
            WHERE request_id = ?
            """,
            (response_text.strip(), new_status, now_iso, resolved_at, request_id),
        )
        conn.commit()

    return get_request_by_id(request_id, db_path=db_path)
