"""
tg_notify.py — уведомления админам в Telegram (вызывается из gateway).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable, List

from dotenv import load_dotenv

_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(_ENV_PATH)

import httpx

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_ADMIN_IDS = [
    int(x.strip())
    for x in os.getenv("TELEGRAM_ADMIN_IDS", "").split(",")
    if x.strip().isdigit()
]


def reload_admin_ids() -> List[int]:
    global TELEGRAM_ADMIN_IDS
    load_dotenv(_ENV_PATH, override=True)
    TELEGRAM_ADMIN_IDS = [
        int(x.strip())
        for x in os.getenv("TELEGRAM_ADMIN_IDS", "").split(",")
        if x.strip().isdigit()
    ]
    return TELEGRAM_ADMIN_IDS


def add_admin_id_to_env(chat_id: int) -> None:
    """Дописывает chat_id в TELEGRAM_ADMIN_IDS в .env (если ещё нет)."""
    global TELEGRAM_ADMIN_IDS
    if chat_id in TELEGRAM_ADMIN_IDS:
        return

    text = _ENV_PATH.read_text(encoding="utf-8") if _ENV_PATH.exists() else ""
    current = [
        int(x.strip())
        for x in os.getenv("TELEGRAM_ADMIN_IDS", "").split(",")
        if x.strip().isdigit()
    ]
    if chat_id not in current:
        current.append(chat_id)
    new_val = ",".join(str(x) for x in current)

    if re.search(r"^TELEGRAM_ADMIN_IDS=.*$", text, flags=re.M):
        text = re.sub(
            r"^TELEGRAM_ADMIN_IDS=.*$",
            f"TELEGRAM_ADMIN_IDS={new_val}",
            text,
            flags=re.M,
        )
    else:
        text = text.rstrip() + f"\nTELEGRAM_ADMIN_IDS={new_val}\n"

    _ENV_PATH.write_text(text, encoding="utf-8")
    os.environ["TELEGRAM_ADMIN_IDS"] = new_val
    TELEGRAM_ADMIN_IDS = current


async def notify_admins(text: str, admin_ids: Iterable[int] | None = None) -> None:
    """Шлёт сообщение всем админам. Тихо игнорирует ошибки (не ломает API)."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", TELEGRAM_BOT_TOKEN).strip()
    ids: List[int] = list(admin_ids) if admin_ids is not None else reload_admin_ids()
    if not token or not ids:
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    async with httpx.AsyncClient(timeout=15.0) as client:
        for chat_id in ids:
            try:
                await client.post(
                    url,
                    json={
                        "chat_id": chat_id,
                        "text": text[:4000],
                        "disable_web_page_preview": True,
                    },
                )
            except Exception:
                pass
