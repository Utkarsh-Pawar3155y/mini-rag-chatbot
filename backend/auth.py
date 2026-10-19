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
    """Initializes the SQLite users database and creates the users table."""
    with get_connection(sqlite_path=db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                hashed_password TEXT NOT NULL,
                role TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def get_user_by_username(username: str, db_path: str = USERS_DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetches a user record by username/email."""
    init_user_db(db_path)
    with get_connection(sqlite_path=db_path, row_factory=True) as conn:
        cursor = conn.cursor()
        cursor.execute(sql("SELECT * FROM users WHERE LOWER(username) = LOWER(?)"), (username.strip(),))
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
    db_path: str = USERS_DB_PATH,
) -> Dict[str, Any]:
    """Creates a new user with a hashed password."""
    init_user_db(db_path)
    user_id = f"usr_{uuid.uuid4().hex[:12]}"
    hashed_pwd = hash_password(password)
    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection(sqlite_path=db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql("""
            INSERT INTO users (id, username, hashed_password, role, created_at)
            VALUES (?, ?, ?, ?, ?)
            """),
            (user_id, username.strip(), hashed_pwd, role, created_at),
        )
        conn.commit()

    return {
        "id": user_id,
        "username": username.strip(),
        "role": role,
        "created_at": created_at,
    }


def seed_default_users(db_path: str = USERS_DB_PATH):
    """Seeds default test accounts for development if they do not exist."""
    init_user_db(db_path)
    default_users = [
        {"username": "hr@example.com", "password": "hr123", "role": "HR"},
        {"username": "minirag.hrteam@gmail.com", "password": "HrTeam@2026", "role": "HR"},
        {"username": "employee@example.com", "password": "employee123", "role": "Employee"},
        {"username": "pawarutkarsh1010@gmail.com", "password": "Utkarsh@123", "role": "Employee"},
    ]

    for user_info in default_users:
        existing = get_user_by_username(user_info["username"], db_path=db_path)
        if not existing:
            create_user(
                username=user_info["username"],
                password=user_info["password"],
                role=user_info["role"],
                db_path=db_path,
            )
        else:
            # Ensure password and role match configured defaults
            hashed_pwd = hash_password(user_info["password"])
            with get_connection(sqlite_path=db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    sql("UPDATE users SET hashed_password = ?, role = ? WHERE LOWER(username) = LOWER(?)"),
                    (hashed_pwd, user_info["role"], user_info["username"].strip()),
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
