"""Unit tests for SQLite auth, persistent favorites, and RBAC permissions."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import auth


def test_auth_and_rbac(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(auth, "DB_PATH", tmp_path / "test_users.db")
    auth.init_db()

    # Default seeded accounts
    admin = auth.authenticate_user("admin", "admin123")
    assert admin is not None and admin["role"] == "admin"
    assert auth.has_permission("admin", "view_experiments") is True
    assert auth.has_permission("admin", "manage_catalog") is True
    assert auth.has_permission("member", "view_experiments") is False
    assert auth.has_permission("member", "manage_catalog") is False
    assert auth.has_permission("guest", "save_favorites") is False
    assert auth.has_permission("guest", "manage_catalog") is False
    assert auth.has_permission("guest", "browse") is True

    # Register new member
    ok, _ = auth.register_user("alice", "secret123")
    assert ok is True
    alice = auth.authenticate_user("alice", "secret123")
    assert alice is not None and alice["role"] == "member"

    # Persistent favorites
    auth.save_user_favorites("alice", ["Inception", "Avatar"])
    assert auth.get_user_favorites("alice") == ["Inception", "Avatar"]
