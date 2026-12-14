"""
Manage who can use the server (roles: admin, editor, viewer). The token is shown ONCE when created.

    python scripts/users.py add asha --role editor
    python scripts/users.py list
    python scripts/users.py remove asha

Uses the users file from configuration.json (default storage/users.json), like the server.
As soon as one user exists, the server asks everyone for a token.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from app.users import ROLES, Users  # noqa: E402
import settings  # noqa: E402

users = Users(settings.load()["users_file"])

ap = argparse.ArgumentParser(description="Manage server users")
sub = ap.add_subparsers(dest="cmd", required=True)
a = sub.add_parser("add", help="add a user (or give an existing one a new token)")
a.add_argument("name")
a.add_argument("--role", choices=ROLES, default="editor")
sub.add_parser("list")
r = sub.add_parser("remove")
r.add_argument("name")
args = ap.parse_args()

if args.cmd == "add":
    token = users.add(args.name, args.role)
    print(f"User '{args.name}' ({args.role}). Their token (shown only now, keep it safe):\n\n  {token}\n")
elif args.cmd == "list":
    for u in users.load():
        print(f"{u['name']:20s} {u['role']}")
    if not users.load():
        print("no users (the server is open to anyone who can reach it, unless api_token is set)")
else:
    print("removed" if users.remove(args.name) else f"no user '{args.name}'")
