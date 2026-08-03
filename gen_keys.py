"""
gen_keys.py — генерация ключей по тарифам в отдельные папки.

Структура:
    keys/
      starter/
        unused.txt              ← копируй отсюда неактивированные для продажи
        batch_YYYYMMDD_HHMMSS.txt
        inventory.csv
      dev/
      pro/

Примеры:
    python gen_keys.py --pack starter --count 20
    python gen_keys.py --all --count 5
    python gen_keys.py --pack dev --count 10 --note "funpay-12" --buyer "batch-A"
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gateway import KEYS_DIR, PACKS, create_keys, init_db  # noqa: E402


def pack_dir(pack: str) -> str:
    path = os.path.join(KEYS_DIR, pack)
    os.makedirs(path, exist_ok=True)
    return path


def append_inventory(pack: str, keys: list[dict], note: str, buyer: str) -> None:
    path = os.path.join(pack_dir(pack), "inventory.csv")
    write_header = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(
                [
                    "api_key",
                    "pack",
                    "token_quota",
                    "valid_days",
                    "note",
                    "buyer",
                    "created_at",
                ]
            )
        now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        for item in keys:
            w.writerow(
                [
                    item["api_key"],
                    item["pack"],
                    item["token_quota"],
                    item["valid_days"],
                    note,
                    buyer,
                    now,
                ]
            )


def write_batch_and_unused(pack: str, keys: list[dict]) -> tuple[str, str]:
    d = pack_dir(pack)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    batch_path = os.path.join(d, f"batch_{stamp}.txt")
    unused_path = os.path.join(d, "unused.txt")

    lines = [k["api_key"] for k in keys]
    with open(batch_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    with open(unused_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return batch_path, unused_path


async def generate_one(
    pack: str,
    count: int,
    note: str,
    buyer: str,
    tokens: int | None,
    days: int | None,
) -> None:
    keys = await create_keys(
        pack=pack,
        count=count,
        note=note,
        buyer=buyer,
        token_quota=tokens,
        valid_days=days,
    )
    batch_path, unused_path = write_batch_and_unused(pack if pack != "custom" else "custom", keys)
    append_inventory(pack if pack != "custom" else "custom", keys, note, buyer)

    print(f"\n[{pack}] created {len(keys)}")
    for item in keys:
        print(f"  {item['api_key']}")
    print(f"  batch : {batch_path}")
    print(f"  unused: {unused_path}  ← копируй отсюда для продажи")


async def amain() -> None:
    parser = argparse.ArgumentParser(description="Generate API keys by tariff packs")
    parser.add_argument("--pack", default="", help=f"Один тариф: {', '.join(PACKS)} | custom")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Сгенерировать сразу starter+dev+pro (по --count на каждый)",
    )
    parser.add_argument("--count", type=int, default=10, help="Сколько ключей на тариф")
    parser.add_argument("--note", default="", help="Метка партии")
    parser.add_argument("--buyer", default="", help="Метка покупателя/партии (для логов)")
    parser.add_argument("--tokens", type=int, default=None, help="Для custom")
    parser.add_argument("--days", type=int, default=None, help="Для custom")
    args = parser.parse_args()

    if args.count < 1 or args.count > 500:
        parser.error("--count must be 1..500")

    await init_db()
    os.makedirs(KEYS_DIR, exist_ok=True)

    if args.all:
        for pack in ("starter", "dev", "pro"):
            await generate_one(pack, args.count, args.note, args.buyer, None, None)
        print(f"\nГотово. Папки: {KEYS_DIR}\\starter|dev|pro\\unused.txt")
        return

    pack = args.pack or "dev"
    if pack == "custom" and (args.tokens is None or args.days is None):
        parser.error("--pack custom requires --tokens and --days")
    if pack not in PACKS and pack != "custom":
        parser.error(f"Unknown pack. Use: {', '.join(PACKS)}, custom, or --all")

    await generate_one(pack, args.count, args.note, args.buyer, args.tokens, args.days)


if __name__ == "__main__":
    asyncio.run(amain())
