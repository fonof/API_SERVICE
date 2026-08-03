"""
tg_admin_bot.py — Telegram-админка для продажи API-ключей.

Запуск:
    python tg_admin_bot.py

Токен и админы берутся из файла .env
(TELEGRAM_BOT_TOKEN, TELEGRAM_ADMIN_IDS).
Первый /start при пустом TELEGRAM_ADMIN_IDS сам запишет твой chat_id.
"""

from __future__ import annotations

import asyncio
import html
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

import httpx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gateway import (  # noqa: E402
    PACKS,
    create_keys,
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
from gen_keys import append_inventory, write_batch_and_unused  # noqa: E402
from tg_notify import (  # noqa: E402
    TELEGRAM_ADMIN_IDS,
    TELEGRAM_BOT_TOKEN,
    add_admin_id_to_env,
    notify_admins,
    reload_admin_ids,
)

API = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"

# Простые FSM-состояния: chat_id -> {"action": "...", ...}
_STATE: Dict[int, Dict[str, Any]] = {}


def is_admin(chat_id: int) -> bool:
    ids = reload_admin_ids()
    if not ids:
        # Первый /start — автоматически становишься админом, ID пишется в .env
        add_admin_id_to_env(chat_id)
        return True
    return chat_id in ids


def main_keyboard() -> Dict[str, Any]:
    return {
        "keyboard": [
            [{"text": "📊 Статистика"}, {"text": "🟢 В аренде"}],
            [{"text": "📦 Неиспользованные"}, {"text": "➕ Сгенерировать"}],
            [{"text": "🔍 Найти ключ"}, {"text": "🚫 Отключить"}],
            [{"text": "✅ Включить"}, {"text": "📜 Логи"}],
        ],
        "resize_keyboard": True,
    }


def packs_keyboard(prefix: str) -> Dict[str, Any]:
    rows = []
    packs = list(PACKS.keys())
    for i in range(0, len(packs), 2):
        row = [{"text": f"{prefix}{packs[i]}"}]
        if i + 1 < len(packs):
            row.append({"text": f"{prefix}{packs[i + 1]}"})
        rows.append(row)
    rows.append([{"text": "⬅️ Меню"}])
    return {"keyboard": rows, "resize_keyboard": True}


def counts_keyboard(prefix: str) -> Dict[str, Any]:
    return {
        "keyboard": [
            [{"text": f"{prefix}5"}, {"text": f"{prefix}10"}, {"text": f"{prefix}20"}],
            [{"text": f"{prefix}50"}, {"text": "⬅️ Меню"}],
        ],
        "resize_keyboard": True,
    }


async def api_call(method: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    async with httpx.AsyncClient(timeout=60.0) as client:
        r = await client.post(f"{API}/{method}", json=payload)
        data = r.json()
        if not data.get("ok"):
            print("TG API error:", data)
        return data


async def send(chat_id: int, text: str, reply_markup: Optional[Dict] = None) -> None:
    payload: Dict[str, Any] = {
        "chat_id": chat_id,
        "text": text[:4000],
        "disable_web_page_preview": True,
    }
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    await api_call("sendMessage", payload)


async def send_document(chat_id: int, path: str, caption: str = "") -> None:
    async with httpx.AsyncClient(timeout=60.0) as client:
        with open(path, "rb") as f:
            files = {"document": (os.path.basename(path), f)}
            data = {"chat_id": str(chat_id), "caption": caption[:1000]}
            await client.post(f"{API}/sendDocument", data=data, files=files)


def esc(s: Any) -> str:
    return html.escape(str(s if s is not None else "-"))


async def cmd_stats(chat_id: int) -> None:
    all_keys = await list_keys(limit=5000)
    by_pack: Dict[str, Dict[str, int]] = {}
    active_rental = 0
    unused = 0
    disabled = 0
    for k in all_keys:
        p = k["pack"]
        by_pack.setdefault(p, {"total": 0, "unused": 0, "rental": 0, "disabled": 0, "other": 0})
        by_pack[p]["total"] += 1
        if k["status"] == "disabled":
            by_pack[p]["disabled"] += 1
            disabled += 1
        elif k["status"] == "active" and not k.get("activated_at"):
            by_pack[p]["unused"] += 1
            unused += 1
        elif k.get("activated_at") and k["status"] == "active":
            by_pack[p]["rental"] += 1
            active_rental += 1
        else:
            by_pack[p]["other"] += 1

    lines = [
        "📊 Статистика ключей",
        f"Всего: {len(all_keys)}",
        f"Не использованы: {unused}",
        f"В аренде (active): {active_rental}",
        f"Отключены: {disabled}",
        "",
        "По тарифам:",
    ]
    for pack, st in sorted(by_pack.items()):
        lines.append(
            f"• {pack}: всего {st['total']} | unused {st['unused']} | "
            f"аренда {st['rental']} | off {st['disabled']}"
        )
    await send(chat_id, "\n".join(lines), main_keyboard())


async def cmd_unused(chat_id: int) -> None:
    await send(chat_id, "Выбери тариф для неиспользованных ключей:", packs_keyboard("UNUSED:"))


async def show_unused_pack(chat_id: int, pack: str) -> None:
    rows = await list_keys(pack=pack, unused_only=True, limit=200)
    if not rows:
        await send(chat_id, f"Нет неиспользованных ключей в «{pack}».", main_keyboard())
        return
    # Текст (первые 30) + файл unused
    preview = "\n".join(r["api_key"] for r in rows[:30])
    text = f"📦 {pack}: {len(rows)} unused\n\n{preview}"
    if len(rows) > 30:
        text += f"\n\n… и ещё {len(rows) - 30} (см. файл)"
    await send(chat_id, text, main_keyboard())

    out_dir = os.path.join(os.path.dirname(__file__), "keys", pack)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "unused.txt")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(r["api_key"] + "\n")
    await send_document(chat_id, path, caption=f"{pack} unused × {len(rows)}")


async def cmd_rental(chat_id: int) -> None:
    rows = await list_keys(status="active", limit=500)
    rented = [r for r in rows if r.get("activated_at")]
    if not rented:
        await send(chat_id, "Сейчас никто не в аренде.", main_keyboard())
        return
    lines = [f"🟢 В аренде: {len(rented)}\n"]
    for i, r in enumerate(rented[:40], 1):
        rem = r["tokens_remaining"]
        quota = r["token_quota"]
        pct = int(100 * rem / quota) if quota else 0
        lines.append(
            f"{i}) {r['pack'].upper()}\n"
            f"Ключ: {r['api_key']}\n"
            f"Осталось: {format_days_left(r.get('days_left'))}\n"
            f"Токены: {r['tokens_used']:,} / {quota:,} (остаток {rem:,}, {pct}%)\n"
            f"Старт: {format_msk(r.get('activated_at'))} МСК\n"
            f"До:    {format_msk(r.get('expires_at'))} МСК\n"
            f"Buyer: {r.get('buyer') or '—'} | IP: {r.get('last_ip') or '—'}\n"
            f"Последний запрос: {format_msk(r.get('last_used_at'))} МСК"
        )
    if len(rented) > 40:
        lines.append(f"\n… ещё {len(rented) - 40}")
    await send(chat_id, "\n\n".join(lines), main_keyboard())


async def cmd_generate_start(chat_id: int) -> None:
    _STATE[chat_id] = {"action": "gen_pack"}
    await send(chat_id, "Какой тариф генерировать?", packs_keyboard("GEN:"))


async def cmd_logs(chat_id: int) -> None:
    logs = await get_usage_logs(limit=25)
    if not logs:
        await send(chat_id, "Логов пока нет.", main_keyboard())
        return
    event_ru = {
        "activate": "активация",
        "chat": "запрос",
        "disable": "отключён",
        "enable": "включён",
    }
    lines = ["📜 Последние события (МСК):\n"]
    for r in logs:
        ev = event_ru.get(r["event"], r["event"])
        lines.append(
            f"• {format_msk(r['created_at'])} МСК — {ev}\n"
            f"  тариф {r.get('pack') or '—'} | tok {r['tokens']} | "
            f"ip {r.get('client_ip') or '—'}\n"
            f"  {r['api_key']}\n"
            f"  {r.get('detail') or ''}".rstrip()
        )
    await send(chat_id, "\n\n".join(lines), main_keyboard())


def format_key_card(row: Dict[str, Any]) -> str:
    rem = row["tokens_remaining"]
    quota = row["token_quota"]
    pct = int(100 * rem / quota) if quota else 0
    return (
        f"🔑 Ключ\n"
        f"{row['api_key']}\n\n"
        f"Тариф: {row['pack']}\n"
        f"Статус: {row['status']}\n"
        f"Токены: {row['tokens_used']:,} / {quota:,}\n"
        f"Остаток: {rem:,} ({pct}%)\n"
        f"Аренда: {format_msk(row.get('activated_at'))} МСК\n"
        f"До: {format_msk(row.get('expires_at'))} МСК\n"
        f"Осталось: {format_days_left(row.get('days_left'))}\n"
        f"Создан: {format_msk(row.get('created_at'))} МСК\n"
        f"Buyer: {row.get('buyer') or '—'}\n"
        f"Note: {row.get('note') or '—'}\n"
        f"Last IP: {row.get('last_ip') or '—'}\n"
        f"Last used: {format_msk(row.get('last_used_at'))} МСК"
    )


async def handle_text(chat_id: int, text: str) -> None:
    text = (text or "").strip()
    state = _STATE.get(chat_id) or {}

    if text in ("/start", "⬅️ Меню", "/menu"):
        _STATE.pop(chat_id, None)
        ids = reload_admin_ids()
        await send(
            chat_id,
            f"Админка API-ключей\n"
            f"Твой chat_id: {chat_id}\n"
            f"Админы в .env: {ids}\n"
            f"Выбери действие:",
            main_keyboard(),
        )
        return

    if text == "📊 Статистика":
        await cmd_stats(chat_id)
        return
    if text == "🟢 В аренде":
        await cmd_rental(chat_id)
        return
    if text == "📦 Неиспользованные":
        await cmd_unused(chat_id)
        return
    if text == "➕ Сгенерировать":
        await cmd_generate_start(chat_id)
        return
    if text == "📜 Логи":
        await cmd_logs(chat_id)
        return
    if text == "🔍 Найти ключ":
        _STATE[chat_id] = {"action": "find"}
        await send(chat_id, "Пришли ключ целиком (sk-...):", main_keyboard())
        return
    if text == "🚫 Отключить":
        _STATE[chat_id] = {"action": "disable"}
        await send(chat_id, "Пришли ключ для ОТКЛЮЧЕНИЯ:", main_keyboard())
        return
    if text == "✅ Включить":
        _STATE[chat_id] = {"action": "enable"}
        await send(chat_id, "Пришли ключ для ВКЛЮЧЕНИЯ:", main_keyboard())
        return

    if text.startswith("UNUSED:"):
        pack = text.split(":", 1)[1].strip()
        await show_unused_pack(chat_id, pack)
        return

    if text.startswith("GEN:") and state.get("action") == "gen_pack":
        pack = text.split(":", 1)[1].strip()
        _STATE[chat_id] = {"action": "gen_count", "pack": pack}
        await send(chat_id, f"Сколько ключей «{pack}»?", counts_keyboard("N:"))
        return

    if text.startswith("N:") and state.get("action") == "gen_count":
        pack = state.get("pack", "dev")
        try:
            count = int(text.split(":", 1)[1])
        except ValueError:
            await send(chat_id, "Неверное число", main_keyboard())
            return
        _STATE.pop(chat_id, None)
        await send(chat_id, f"Генерирую {count} × {pack}...")
        keys = await create_keys(pack=pack, count=count, note="tg-admin")
        batch_path, unused_path = write_batch_and_unused(pack, keys)
        append_inventory(pack, keys, "tg-admin", "")
        preview = "\n".join(k["api_key"] for k in keys[:20])
        await send(
            chat_id,
            f"✅ Создано {len(keys)} ключей [{pack}]\n\n{preview}"
            + (f"\n\n… ещё {len(keys) - 20}" if len(keys) > 20 else ""),
            main_keyboard(),
        )
        await send_document(chat_id, unused_path, caption=f"{pack} unused (дописан)")
        await send_document(chat_id, batch_path, caption=f"{pack} batch")
        return

    if state.get("action") == "find" and text.startswith("sk-"):
        _STATE.pop(chat_id, None)
        row = await get_key_row(text)
        if not row:
            await send(chat_id, "Ключ не найден", main_keyboard())
            return
        await send(chat_id, format_key_card(key_admin_view(row)), main_keyboard())
        return

    if state.get("action") == "disable" and text.startswith("sk-"):
        _STATE.pop(chat_id, None)
        try:
            row = await disable_key(text, reason="disabled via telegram")
            await send(chat_id, "🚫 Отключён\n\n" + format_key_card(row), main_keyboard())
        except ValueError as exc:
            await send(chat_id, str(exc), main_keyboard())
        return

    if state.get("action") == "enable" and text.startswith("sk-"):
        _STATE.pop(chat_id, None)
        try:
            row = await enable_key(text)
            await send(chat_id, "✅ Включён\n\n" + format_key_card(row), main_keyboard())
        except ValueError as exc:
            await send(chat_id, str(exc), main_keyboard())
        return

    # Привязка buyer: /buyer sk-xxx name
    if text.startswith("/buyer "):
        parts = text.split(maxsplit=2)
        if len(parts) < 3:
            await send(chat_id, "Формат: /buyer sk-xxx funpay:ivan", main_keyboard())
            return
        try:
            row = await set_key_buyer(parts[1], parts[2])
            await send(chat_id, "Buyer обновлён\n\n" + format_key_card(row), main_keyboard())
        except ValueError as exc:
            await send(chat_id, str(exc), main_keyboard())
        return

    await send(chat_id, "Не понял. Жми кнопки меню или /start", main_keyboard())


async def process_update(upd: Dict[str, Any]) -> None:
    msg = upd.get("message") or upd.get("edited_message")
    if not msg:
        return
    chat = msg.get("chat") or {}
    chat_id = int(chat.get("id"))
    text = msg.get("text") or ""

    if not is_admin(chat_id):
        await send(
            chat_id,
            f"Нет доступа.\nТвой chat_id: {chat_id}\n"
            f"Добавь его в TELEGRAM_ADMIN_IDS",
        )
        return

    await handle_text(chat_id, text)


async def poll_loop() -> None:
    if not TELEGRAM_BOT_TOKEN:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN")
    if not TELEGRAM_ADMIN_IDS:
        print("WARNING: TELEGRAM_ADMIN_IDS пуст — после /start увидишь chat_id")

    await init_db()
    print("TG admin bot started. Admins:", TELEGRAM_ADMIN_IDS)
    await notify_admins("🤖 Admin bot online")

    offset = 0
    async with httpx.AsyncClient(timeout=90.0) as client:
        while True:
            try:
                r = await client.get(
                    f"{API}/getUpdates",
                    params={"timeout": 50, "offset": offset},
                )
                data = r.json()
                if not data.get("ok"):
                    await asyncio.sleep(2)
                    continue
                for upd in data.get("result") or []:
                    offset = max(offset, int(upd["update_id"]) + 1)
                    try:
                        await process_update(upd)
                    except Exception as exc:
                        print("update error:", exc)
            except Exception as exc:
                print("poll error:", exc)
                await asyncio.sleep(3)


if __name__ == "__main__":
    asyncio.run(poll_loop())
