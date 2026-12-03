"""Lightweight SQLite authentication, persistent per-user favorites, and RBAC (Guest / Member / Admin)."""

import hashlib
import hmac
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, List
import secrets

from src.utils.config import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "processed" / "users.db"

ROLE_PERMISSIONS = {
    "guest": {"browse", "detail", "recommend", "trailer"},
    "member": {"browse", "detail", "recommend", "trailer", "save_favorites"},
    "admin": {"browse", "detail", "recommend", "trailer", "save_favorites", "view_experiments", "manage_catalog"},
}


def _hash_password(password: str, salt: str | None = None) -> str:
    salt_hex = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 100_000).hex()
    return f"{salt_hex}${digest}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, expected_hex = stored.split("$", 1)
        actual = _hash_password(password, salt=salt_hex).split("$", 1)[1]
        return hmac.compare_digest(actual, expected_hex)
    except Exception:
        return False


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create users table and seed default admin/member accounts if absent."""
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'member',
                favorites_json TEXT NOT NULL DEFAULT '[]'
            )
            """
        )
        for uname, pwd, role in [("admin", "admin123", "admin"), ("member", "member123", "member")]:
            exists = conn.execute("SELECT 1 FROM users WHERE username = ?", (uname,)).fetchone()
            if not exists:
                conn.execute(
                    "INSERT INTO users (username, password_hash, role, favorites_json) VALUES (?, ?, ?, '[]')",
                    (uname, _hash_password(pwd), role),
                )
        conn.commit()


def register_user(username: str, password: str, role: str = "member") -> tuple[bool, str]:
    init_db()
    clean_u = username.strip()
    if len(clean_u) < 3 or len(password) < 4:
        return False, "Tên đăng nhập tối thiểu 3 ký tự và mật khẩu tối thiểu 4 ký tự."
    if role not in ("member", "admin"):
        role = "member"
    try:
        with _get_conn() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash, role, favorites_json) VALUES (?, ?, ?, '[]')",
                (clean_u, _hash_password(password), role),
            )
            conn.commit()
        return True, "Đăng ký thành công!"
    except sqlite3.IntegrityError:
        return False, "Tên đăng nhập đã tồn tại."


def authenticate_user(username: str, password: str) -> Dict[str, Any] | None:
    init_db()
    with _get_conn() as conn:
        row = conn.execute("SELECT username, password_hash, role, favorites_json FROM users WHERE username = ?", (username.strip(),)).fetchone()
        if not row or not _verify_password(password, row["password_hash"]):
            return None
        return {
            "username": row["username"],
            "role": row["role"],
            "favorites": json.loads(row["favorites_json"] or "[]"),
        }


def get_user_favorites(username: str) -> List[str]:
    init_db()
    with _get_conn() as conn:
        row = conn.execute("SELECT favorites_json FROM users WHERE username = ?", (username,)).fetchone()
        return json.loads(row["favorites_json"] or "[]") if row else []


def save_user_favorites(username: str, favorites: List[str]) -> None:
    init_db()
    with _get_conn() as conn:
        conn.execute(
            "UPDATE users SET favorites_json = ? WHERE username = ?",
            (json.dumps(favorites, ensure_ascii=False), username),
        )
        conn.commit()


def has_permission(role: str, perm: str) -> bool:
    return perm in ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["guest"])
