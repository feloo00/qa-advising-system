"""Sign-in for the deployed app: salted PBKDF2 password hashes, fixed role per account, lockout after repeated failures.

Users come from (first found):
  1. Streamlit secrets    [users.<name>]  password_hash = "...", role = "qa"
  2. a users.json file    (path in QA_USERS_FILE, default ./users.json) - create it with:  python -m qa_system.auth add <name> <role>
If neither exists the app runs in open demo mode (role picker) unless QA_REQUIRE_LOGIN=1, in which case it refuses to start.
Roles: qa (QA Officer), advisor (Department head / Advisor), faculty (Faculty member).
"""
from __future__ import annotations

import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
from pathlib import Path

from .archive import ROLES
from .config import ROOT

ROLE_ALIASES = {"qa": "QA Officer (full access)", "advisor": "Department head / Advisor", "faculty": "Faculty member"}
ITERATIONS = 240_000
MAX_FAILS, LOCK_SECONDS, SESSION_HOURS = 5, 300, 8


def users_file() -> Path:
    return Path(os.environ.get("QA_USERS_FILE", ROOT / "users.json"))


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${h.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, it, salt, h = stored.split("$")
        calc = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(it))
        return algo == "pbkdf2_sha256" and hmac.compare_digest(calc.hex(), h)
    except Exception:
        return False


def load_users(secrets_users: dict | None = None) -> dict:
    users: dict = {}
    if secrets_users:
        users.update({k: dict(v) for k, v in secrets_users.items()})
    f = users_file()
    if f.exists():
        users.update(json.loads(f.read_text(encoding="utf-8")))
    return users


def role_name(role: str) -> str:
    return ROLE_ALIASES.get(role, role)


class Throttle:
    """In-memory failed-login counter per user name (shared across sessions of the process)."""

    def __init__(self):
        self.fails: dict[str, tuple[int, float]] = {}

    def locked(self, user: str) -> int:
        n, until = self.fails.get(user, (0, 0.0))
        return int(until - time.time()) if n >= MAX_FAILS and until > time.time() else 0

    def fail(self, user: str):
        n, until = self.fails.get(user, (0, 0.0))
        n = 0 if (n >= MAX_FAILS and until <= time.time()) else n
        self.fails[user] = (n + 1, time.time() + LOCK_SECONDS)

    def ok(self, user: str):
        self.fails.pop(user, None)


def authenticate(users: dict, throttle: Throttle, name: str, password: str):
    """Returns (role, message).  Same message for unknown user and wrong password."""
    name = name.strip().lower()
    wait = throttle.locked(name)
    if wait:
        return None, f"Too many attempts. Try again in {wait // 60 + 1} min."
    u = users.get(name)
    # always do one hash so timing does not reveal whether the user exists
    stored = u["password_hash"] if u else hash_password("x", b"0" * 16)
    good = verify_password(password, stored)
    if u and good:
        throttle.ok(name)
        return role_name(u["role"]), ""
    throttle.fail(name)
    return None, "Wrong user name or password."


# ------------------------------------------------------------------------------ CLI
def _save(users: dict):
    users_file().write_text(json.dumps(users, indent=2), encoding="utf-8")


def main(argv: list[str]):
    cmd = argv[0] if argv else "help"
    users = json.loads(users_file().read_text(encoding="utf-8")) if users_file().exists() else {}
    if cmd == "add" and len(argv) == 3:
        name, role = argv[1].lower(), argv[2]
        if role_name(role) not in ROLES:
            sys.exit(f"Role must be one of {list(ROLE_ALIASES)}")
        pw = getpass.getpass("Password (min 10 chars): ")
        if len(pw) < 10 or pw != getpass.getpass("Repeat: "):
            sys.exit("Passwords differ or are shorter than 10 characters.")
        users[name] = {"password_hash": hash_password(pw), "role": role}
        _save(users)
        print(f"Saved {name} ({role}) to {users_file()}")
    elif cmd == "remove" and len(argv) == 2:
        users.pop(argv[1].lower(), None)
        _save(users)
        print("Removed.")
    elif cmd == "hash" and len(argv) == 3:
        # for Streamlit Cloud: paste the printed block into the app's Secrets
        pw = getpass.getpass("Password (min 10 chars): ")
        if len(pw) < 10:
            sys.exit("Use at least 10 characters.")
        print(f'\n[users.{argv[1].lower()}]\npassword_hash = "{hash_password(pw)}"\nrole = "{argv[2]}"')
    elif cmd == "list":
        for n, u in users.items():
            print(n, u["role"])
    else:
        print("usage: python -m qa_system.auth add <name> <qa|advisor|faculty> | hash <name> <role> | remove <name> | list")


if __name__ == "__main__":
    main(sys.argv[1:])
