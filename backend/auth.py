import os
import sqlite3
import uuid
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict, Any, List

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from db_utils import get_connection, sql, dict_row, is_postgres

# ============================================================
# CONFIGURATION
# ============================================================

USERS_DB_PATH = os.path.join(os.path.dirname(__file__), "data", "users.db")
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "mini-hr-rag-chatbot-dev-secret-key-2026")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))

security_scheme = HTTPBearer(auto_error=False)


# ============================================================
# PASSWORD HASHING
# ============================================================

def hash_password(password: str) -> str:
    """Hashes a plain text password using bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifies a plain password against a bcrypt hash."""
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))
    except Exception:
        return False


# ============================================================
# DATABASE MANAGEMENT
# ============================================================

def init_user_db(db_path: str = USERS_DB_PATH):
    """Initializes the users database and ensures employee_id and full_name columns exist."""
    with get_connection(sqlite_path=db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                employee_id TEXT UNIQUE,
                full_name TEXT,
                hashed_password TEXT NOT NULL,
                role TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()

        # Safe schema migration for existing databases
        if is_postgres():
            try:
                cursor.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS employee_id TEXT")
                cursor.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS full_name TEXT")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_users_employee_id ON users(employee_id)")
                conn.commit()
            except Exception as e:
                print("[Auth] Postgres schema migration notice:", e)
                try:
                    conn.rollback()
                except Exception:
                    pass
        else:
            try:
                cursor.execute("PRAGMA table_info(users)")
                cols = [row[1] for row in cursor.fetchall()]
                if "employee_id" not in cols:
                    cursor.execute("ALTER TABLE users ADD COLUMN employee_id TEXT")
                if "full_name" not in cols:
                    cursor.execute("ALTER TABLE users ADD COLUMN full_name TEXT")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_users_employee_id ON users(employee_id)")
                conn.commit()
            except Exception as e:
                print("[Auth] SQLite schema migration notice:", e)


def get_user_by_username(username: str, db_path: str = USERS_DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetches a user record by username/email."""
    init_user_db(db_path)
    with get_connection(sqlite_path=db_path, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute(sql("SELECT * FROM users WHERE LOWER(username) = LOWER(?)"), (username.strip(),))
        row = cursor.fetchone()
        return dict_row(row) if row else None


def get_user_by_employee_id(employee_id: str, db_path: str = USERS_DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetches a user record by Employee-ID."""
    init_user_db(db_path)
    clean_emp = employee_id.strip()
    with get_connection(sqlite_path=db_path, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("SELECT * FROM users WHERE (employee_id IS NOT NULL AND LOWER(employee_id) = LOWER(?)) OR LOWER(username) = LOWER(?)"),
            (clean_emp, clean_emp)
        )
        row = cursor.fetchone()
        return dict_row(row) if row else None


def get_user_by_identifier(identifier: str, db_path: str = USERS_DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetches a user record by either Employee-ID or Username/Email."""
    init_user_db(db_path)
    clean_id = identifier.strip()
    with get_connection(sqlite_path=db_path, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("""
            SELECT * FROM users 
            WHERE LOWER(username) = LOWER(?) 
               OR (employee_id IS NOT NULL AND LOWER(employee_id) = LOWER(?))
            """),
            (clean_id, clean_id),
        )
        row = cursor.fetchone()
        return dict_row(row) if row else None


def get_user_by_id(user_id: str, db_path: str = USERS_DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetches a user record by unique user_id."""
    init_user_db(db_path)
    with get_connection(sqlite_path=db_path, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute(sql("SELECT * FROM users WHERE id = ?"), (user_id,))
        row = cursor.fetchone()
        return dict_row(row) if row else None


def create_user(
    username: str,
    password: str,
    role: str,
    employee_id: Optional[str] = None,
    full_name: Optional[str] = None,
    db_path: str = USERS_DB_PATH,
) -> Dict[str, Any]:
    """Creates a new user with a hashed password."""
    init_user_db(db_path)
    user_id = f"usr_{uuid.uuid4().hex[:12]}"
    hashed_pwd = hash_password(password)
    created_at = datetime.now(timezone.utc).isoformat()
    clean_emp = employee_id.strip().upper() if employee_id else None
    clean_name = full_name.strip() if full_name else None

    with get_connection(sqlite_path=db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("""
            INSERT INTO users (id, username, employee_id, full_name, hashed_password, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """),
            (user_id, username.strip(), clean_emp, clean_name, hashed_pwd, role, created_at),
        )
        conn.commit()

    return {
        "id": user_id,
        "username": username.strip(),
        "employee_id": clean_emp or username.strip(),
        "full_name": clean_name or username.strip(),
        "name": clean_name or username.strip(),
        "role": role,
        "created_at": created_at,
    }


def create_employee_user(
    employee_id: str,
    name: str,
    password: str,
    db_path: str = USERS_DB_PATH,
) -> Dict[str, Any]:
    """Creates a permanent employee user with Employee ID, Name, and Password. Role is always 'Employee'."""
    init_user_db(db_path)
    clean_emp_id = employee_id.strip().upper()
    clean_name = name.strip()
    user_id = f"usr_{uuid.uuid4().hex[:12]}"
    hashed_pwd = hash_password(password)
    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection(sqlite_path=db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("""
            INSERT INTO users (id, username, employee_id, full_name, hashed_password, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """),
            (user_id, clean_emp_id, clean_emp_id, clean_name, hashed_pwd, "Employee", created_at),
        )
        conn.commit()

    return {
        "id": user_id,
        "username": clean_emp_id,
        "employee_id": clean_emp_id,
        "full_name": clean_name,
        "name": clean_name,
        "role": "Employee",
        "created_at": created_at,
    }


def seed_default_users(db_path: str = USERS_DB_PATH):
    """Seeds default test accounts for development if they do not exist."""
    init_user_db(db_path)
    default_users = [
        {"username": "hr@example.com", "employee_id": "HR-001", "full_name": "HR Admin", "password": "hr123", "role": "HR"},
        {"username": "hrteam.ucc@gmail.com", "employee_id": "HR-002", "full_name": "UCC HR Team", "password": "ucchrteam@2026", "role": "HR"},
        {"username": "employee@example.com", "employee_id": "EMP-001", "full_name": "Demo Employee", "password": "employee123", "role": "Employee"},
        {"username": "pawarutkarsh1010@gmail.com", "employee_id": "EMP-1010", "full_name": "Utkarsh Pawar", "password": "Utkarsh@123", "role": "Employee"},
    ]

    for user_info in default_users:
        existing = get_user_by_username(user_info["username"], db_path=db_path)
        if not existing and user_info.get("employee_id"):
            existing = get_user_by_employee_id(user_info["employee_id"], db_path=db_path)
        if not existing:
            create_user(
                username=user_info["username"],
                password=user_info["password"],
                role=user_info["role"],
                employee_id=user_info.get("employee_id"),
                full_name=user_info.get("full_name"),
                db_path=db_path,
            )
        else:
            # Ensure password, role, employee_id, and full_name match configured defaults
            hashed_pwd = hash_password(user_info["password"])
            with get_connection(sqlite_path=db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    sql("UPDATE users SET hashed_password = ?, role = ?, employee_id = COALESCE(employee_id, ?), full_name = COALESCE(full_name, ?) WHERE id = ?"),
                    (hashed_pwd, user_info["role"], user_info.get("employee_id"), user_info.get("full_name"), existing["id"]),
                )
                conn.commit()


# ============================================================
# JWT TOKEN MANAGEMENT
# ============================================================

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Generates a signed JWT access token."""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)

    to_encode.update({"exp": expire, "iat": datetime.now(timezone.utc)})
    encoded_jwt = jwt.encode(to_encode, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return encoded_jwt


def decode_access_token(token: str) -> Optional[dict]:
    """Decodes and validates a JWT access token."""
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        return payload
    except Exception:
        return None


# ============================================================
# FASTAPI DEPENDENCIES (AUTHENTICATION & RBAC)
# ============================================================

async def get_current_user(
    auth_header: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme),
) -> Dict[str, Any]:
    """Dependency that authenticates the user via Bearer JWT token."""
    if not auth_header or not auth_header.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = auth_header.credentials
    payload = decode_access_token(token)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User associated with token not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {
        "id": user["id"],
        "username": user["username"],
        "employee_id": user.get("employee_id") or user["username"],
        "name": user.get("full_name") or user["username"],
        "full_name": user.get("full_name") or user["username"],
        "role": user["role"],
        "created_at": user["created_at"],
    }


def require_role(allowed_roles: List[str]):
    """Factory dependency that restricts endpoint access to specified roles."""
    async def role_checker(current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        user_role = current_user.get("role")
        if user_role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access forbidden: '{user_role}' role is not authorized for this operation. Required: {allowed_roles}",
            )
        return current_user

    return role_checker


# Role-specific dependency shortcuts
require_hr = require_role(["HR"])
require_employee = require_role(["Employee"])
require_authenticated = get_current_user
