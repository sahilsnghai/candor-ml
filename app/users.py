"""
Users and roles (ISSUES E-6). Optional: with no users file and no AUTOML_API_TOKEN, everyone is the
local admin (single-user laptop use stays zero-config).

storage/users.json (or AUTOML_USERS_FILE) holds one entry per person; tokens are stored only as a
SHA-256 hash, so the file doesn't reveal them. Manage it with:  python scripts/users.py add asha --role editor

Roles
  admin   everything: all users' data, storage cleanup, putting any model in use
  editor  uploads data, trains, predicts; sees and changes only their OWN datasets and runs
  viewer  reads every run and predicts, but can't upload, train, delete or change anything
AUTOML_API_TOKEN (the older single shared token) still works and counts as an admin called "admin".
"""
import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path

ROLES = ("admin", "editor", "viewer")
LOCAL = {"name": "local", "role": "admin"}


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Users:
    def __init__(self, path: Path, legacy_token: str = None):
        self.path, self.legacy = Path(path), legacy_token

    def load(self) -> list:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, ValueError):
            return []

    def save(self, users: list):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(users, indent=2))
        os.chmod(tmp, 0o600)   # only the server's own account may read it
        tmp.replace(self.path)

    @property
    def enabled(self) -> bool:
        return bool(self.legacy) or bool(self.load())

    def resolve(self, token: str):
        """The user a token belongs to, or None. With auth off, everyone is the local admin."""
        if not self.enabled:
            return LOCAL
        if not token:
            return None
        if self.legacy and hmac.compare_digest(token.encode(), self.legacy.encode()):
            return {"name": "admin", "role": "admin"}
        h = token_hash(token)
        for u in self.load():
            if hmac.compare_digest(h, u.get("token_sha256", "")):
                return {"name": u["name"], "role": u.get("role", "viewer")}
        return None

    def add(self, name: str, role: str) -> str:
        if role not in ROLES:
            raise ValueError(f"role must be one of {list(ROLES)}")
        users = [u for u in self.load() if u["name"] != name]
        token = secrets.token_urlsafe(24)
        users.append({"name": name, "role": role, "token_sha256": token_hash(token)})
        self.save(users)
        return token

    def remove(self, name: str) -> bool:
        users = self.load()
        kept = [u for u in users if u["name"] != name]
        self.save(kept)
        return len(kept) < len(users)


def can_see(user: dict, owner) -> bool:
    """Admins and viewers see everything; editors see their own items (and items from before users existed)."""
    return user["role"] in ("admin", "viewer") or owner in (None, user["name"])


def can_change(user: dict, owner) -> bool:
    return user["role"] == "admin" or (user["role"] == "editor" and owner in (None, user["name"]))
