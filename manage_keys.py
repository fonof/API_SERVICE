"""
manage_keys.py — список / отзыв / включение / логи ключей.

Примеры:
    python manage_keys.py list
    python manage_keys.py list --pack dev
    python manage_keys.py list --pack starter --unused
    python manage_keys.py show sk-xxxx
    python manage_keys.py disable sk-xxxx --reason "refund funpay"
    python manage_keys.py enable sk-xxxx
    python manage_keys.py buyer sk-xxxx --name "funpay:ivan"
    python manage_keys.py logs --limit 30
    python manage_keys.py logs --key sk-xxxx
    python manage_keys.py export-unused --pack starter
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gateway import (  # noqa: E402
    KEYS_DIR,
    disable_key,
    enable_key,
    format_days_left,
    format_msk,
    get_key_row,
    get_usage_logs,
    init_db,
    key_admin_view,
    list_keys,
    set_key_buyer,
)


def fmt_key(row: dict) -> str:
    return (
        f"{row['api_key']}\n"
        f"  pack={row['pack']} status={row['status']} "
        f"tokens={row['tokens_used']}/{row['token_quota']} rem={row['tokens_remaining']}\n"
        f"  rental: {format_msk(row.get('activated_at'))} МСК → "
        f"{format_msk(row.get('expires_at'))} МСК "
        f"({format_days_left(row.get('days_left'))})\n"
        f"  buyer={row.get('buyer') or '—'} note={row.get('note') or '—'} "
        f"last_ip={row.get('last_ip') or '—'} "
        f"last_used={format_msk(row.get('last_used_at'))} МСК"
    )


async def cmd_list(args: argparse.Namespace) -> None:
    rows = await list_keys(
        pack=args.pack or None,
        status=args.status or None,
        unused_only=bool(args.unused),
        limit=args.limit,
    )
    print(f"Found {len(rows)} key(s)\n")
    for row in rows:
        print(fmt_key(row))
        print()


async def cmd_show(args: argparse.Namespace) -> None:
    row = await get_key_row(args.key)
    if not row:
        print("Key not found")
        sys.exit(1)
    print(fmt_key(key_admin_view(row)))


async def cmd_disable(args: argparse.Namespace) -> None:
    try:
        row = await disable_key(args.key, reason=args.reason or "")
    except ValueError as exc:
        print(exc)
        sys.exit(1)
    print("Disabled:")
    print(fmt_key(row))


async def cmd_enable(args: argparse.Namespace) -> None:
    try:
        row = await enable_key(args.key)
    except ValueError as exc:
        print(exc)
        sys.exit(1)
    print("Enabled:")
    print(fmt_key(row))


async def cmd_buyer(args: argparse.Namespace) -> None:
    try:
        row = await set_key_buyer(args.key, args.name)
    except ValueError as exc:
        print(exc)
        sys.exit(1)
    print("Updated buyer:")
    print(fmt_key(row))


async def cmd_logs(args: argparse.Namespace) -> None:
    rows = await get_usage_logs(api_key=args.key or None, pack=args.pack or None, limit=args.limit)
    print(f"Logs: {len(rows)}\n")
    for r in rows:
        print(
            f"{format_msk(r['created_at'])} МСК  {r['event']:8}  tokens={r['tokens']:<6}  "
            f"ip={r.get('client_ip') or '—':<16}  "
            f"key={r['api_key'][:22]}...  {r.get('detail') or ''}"
        )
        if r.get("user_agent"):
            print(f"           ua={r['user_agent'][:120]}")


async def cmd_export_unused(args: argparse.Namespace) -> None:
    pack = args.pack
    if not pack:
        print("--pack required")
        sys.exit(1)
    rows = await list_keys(pack=pack, unused_only=True, limit=5000)
    out_dir = os.path.join(KEYS_DIR, pack)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "unused.txt")
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(row["api_key"] + "\n")
    print(f"Exported {len(rows)} unused {pack} keys → {path}")


async def amain() -> None:
    parser = argparse.ArgumentParser(description="Manage API keys")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="Список ключей")
    p_list.add_argument("--pack", default="")
    p_list.add_argument("--status", default="")
    p_list.add_argument("--unused", action="store_true")
    p_list.add_argument("--limit", type=int, default=100)

    p_show = sub.add_parser("show", help="Карточка ключа")
    p_show.add_argument("key")

    p_dis = sub.add_parser("disable", help="Остановить ключ у клиента")
    p_dis.add_argument("key")
    p_dis.add_argument("--reason", default="")

    p_en = sub.add_parser("enable", help="Включить ключ обратно")
    p_en.add_argument("key")

    p_buy = sub.add_parser("buyer", help="Привязать метку покупателя")
    p_buy.add_argument("key")
    p_buy.add_argument("--name", required=True)

    p_logs = sub.add_parser("logs", help="Логи использования")
    p_logs.add_argument("--key", default="")
    p_logs.add_argument("--pack", default="")
    p_logs.add_argument("--limit", type=int, default=50)

    p_exp = sub.add_parser("export-unused", help="Пересобрать unused.txt из БД")
    p_exp.add_argument("--pack", required=True)

    args = parser.parse_args()
    await init_db()

    handlers = {
        "list": cmd_list,
        "show": cmd_show,
        "disable": cmd_disable,
        "enable": cmd_enable,
        "buyer": cmd_buyer,
        "logs": cmd_logs,
        "export-unused": cmd_export_unused,
    }
    await handlers[args.cmd](args)


if __name__ == "__main__":
    asyncio.run(amain())
