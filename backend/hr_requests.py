import os
import sqlite3
import json
import uuid
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

from db_utils import get_connection, sql, dict_row, dict_rows, is_postgres

REQUESTS_DB_PATH = os.path.join(os.path.dirname(__file__), "data", "hr_requests.db")


def init_requests_db(db_path: str = REQUESTS_DB_PATH):
    """Initializes the SQLite database table for employee HR requests."""
    with get_connection(sqlite_path=db_path) as conn:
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
    """Creates a new HR ticket/request with sequential serial numbering starting from 1."""
    init_requests_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    sources_json = json.dumps(sources or [])

    with get_connection(sqlite_path=db_path) as conn:
        cursor = conn.cursor()

        # Calculate next serial request_id starting from 1
        cursor.execute(sql("SELECT request_id FROM hr_requests"))
        rows = cursor.fetchall()
        max_id = 0
        for row in rows:
            val = row[0] if isinstance(row, (tuple, list)) else (row.get("request_id") if isinstance(row, dict) else None)
            if val is not None:
                cleaned = str(val).replace("REQ-", "").replace("#", "").strip()
                if cleaned.isdigit():
                    num = int(cleaned)
                    if num > max_id:
                        max_id = num
        request_id = str(max_id + 1)

        cursor.execute(
            sql("""
            INSERT INTO hr_requests (
                request_id, employee_id, employee_username, question, search_query,
                retrieved_context, sources, status, hr_response, created_at, updated_at, resolved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Pending', '', ?, ?, NULL)
            """),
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


def _parse_sources(data: dict) -> dict:
    """Parses the JSON sources field in a request dict."""
    try:
        data["sources"] = json.loads(data["sources"]) if data["sources"] else []
    except Exception:
        data["sources"] = []
    return data


def get_request_by_id(request_id: str, db_path: str = REQUESTS_DB_PATH) -> Optional[Dict[str, Any]]:
    """Retrieves a single HR request by request_id."""
    init_requests_db(db_path)
    with get_connection(sqlite_path=db_path, row_factory=True) as conn:
        cursor = conn.cursor()
        cleaned = str(request_id).replace("REQ-", "").replace("#", "").strip()
        cursor.execute(
            sql("SELECT * FROM hr_requests WHERE request_id = ? OR request_id = ?"),
            (str(request_id), cleaned),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return _parse_sources(dict_row(row))


def get_requests_for_employee(employee_id: str, db_path: str = REQUESTS_DB_PATH) -> List[Dict[str, Any]]:
    """Retrieves all requests submitted by a specific employee, sorted newest first."""
    init_requests_db(db_path)
    with get_connection(sqlite_path=db_path, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("SELECT * FROM hr_requests WHERE employee_id = ? ORDER BY created_at DESC"),
            (employee_id,),
        )
        rows = cursor.fetchall()
        result = [_parse_sources(dict_row(r)) for r in rows]
        try:
            result.sort(
                key=lambda x: int(str(x.get("request_id", 0)).replace("REQ-", "").replace("#", "")),
                reverse=True,
            )
        except Exception:
            pass
        return result


def get_all_hr_requests(
    status_filter: Optional[str] = None,
    db_path: str = REQUESTS_DB_PATH
) -> List[Dict[str, Any]]:
    """Retrieves all requests for the HR dashboard queue with optional status filtering, sorted newest first."""
    init_requests_db(db_path)
    with get_connection(sqlite_path=db_path, row_factory=True) as conn:
        cursor = conn.cursor()
        if status_filter:
            cursor.execute(
                sql("SELECT * FROM hr_requests WHERE status = ? ORDER BY created_at DESC"),
                (status_filter,),
            )
        else:
            cursor.execute("SELECT * FROM hr_requests ORDER BY created_at DESC")
        rows = cursor.fetchall()
        result = [_parse_sources(dict_row(r)) for r in rows]
        try:
            result.sort(
                key=lambda x: int(str(x.get("request_id", 0)).replace("REQ-", "").replace("#", "")),
                reverse=True,
            )
        except Exception:
            pass
        return result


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

    existing = get_request_by_id(request_id, db_path=db_path)
    if not existing:
        return None
    actual_id = existing["request_id"]

    with get_connection(sqlite_path=db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("""
            UPDATE hr_requests
            SET hr_response = ?, status = ?, updated_at = ?, resolved_at = ?
            WHERE request_id = ?
            """),
            (response_text.strip(), new_status, now_iso, resolved_at, actual_id),
        )
        conn.commit()

    return get_request_by_id(actual_id, db_path=db_path)
