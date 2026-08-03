# API Service

Продажа доступа к своей LLM через OpenAI-совместимый API.

Клиент подключается как к обычному OpenAI endpoint (Cursor, скрипты, что угодно с `base_url` + ключ). Снаружи одна модель — `coder-v1`. Внутри запросы идут на свой инференс, с ключами, квотами и сроком жизни тарифа.

## Зачем это

Чтобы не светить GPU-бэкенд и не раздавать бесконечный доступ. Есть публичный URL, ключи `sk-…`, пакеты (starter / dev / pro), списание токенов с наценкой (`BILLING_MULTIPLIER`). Админка — Telegram-бот: выдать ключ, отключить, посмотреть расход.

## Схема

```
клиент  →  gateway (Railway)  →  Modal / vLLM (GPU)
              ключи, квота
```

- `gateway.py` — FastAPI: `/v1/chat/completions`, проверка ключа, биллинг, SQLite.
- `modal_app.py` — модель на GPU через [Modal](https://modal.com) и vLLM. URL инференса только в `MODAL_URL`, клиенту он не отдаётся.
- `tg_admin_bot.py` — бот для ключей и статистики (на Railway поднимается вместе со шлюзом).

Modal нужен потому что модель сидит на GPU. Без своего железа это самый прямой способ крутить vLLM и платить за время контейнера. Деплой: `modal deploy modal_app.py`, полученный URL — в `MODAL_URL`.

## Ограничения

- Это не Cursor Composer и не GPT/Claude. Качество agent-режима (инструменты, Shell, длинный рефакторинг) заметно слабее больших закрытых моделей.
- После простоя Modal холодный старт — модель снова грузится в GPU, ответ может задержаться на десятки секунд.
- Контекст и скорость упираются в выбранный GPU и настройки vLLM в `modal_app.py`.
- Квота считается с множителем: клиентские токены ≠ сырые токены апстрима один в один.
- Секреты и база (`/.env`, `users.db`, `keys/`) живут вне git. Без `MODAL_URL` и ключей шлюз сам по себе ничего не отвечает.

## Подключение

| | |
|--|--|
| Base URL | `https://<gateway>/v1` (локально `http://127.0.0.1:8000/v1`) |
| API Key | `sk-…` |
| Model | `coder-v1` |

`GET /health` — жив ли шлюз.  
`GET /v1/models` — список моделей.  
`GET /v1/key` + `Authorization: Bearer sk-…` — остаток квоты.

## Запуск

Локально:

```bash
pip install -r requirements.txt
cp .env.example .env   # Windows: copy .env.example .env
uvicorn gateway:app --host 127.0.0.1 --port 8000
```

Ключи: `python gen_keys.py --pack starter --count 5`  
Бот: `python tg_admin_bot.py` (нужен `TELEGRAM_BOT_TOKEN` в `.env`)

Railway: `Dockerfile` + `railway.toml`, переменные как в `.env.railway.example`, volume на `/data` под `users.db` и `keys/`.

Обязательные переменные: `MODAL_URL`, `UPSTREAM_MODEL`, `PUBLIC_MODEL`, `ADMIN_SECRET`. Для бота ещё telegram-токен и id админов.

## Что в репо

| | |
|--|--|
| `gateway.py` | API и биллинг |
| `modal_app.py` | инференс на Modal |
| `tg_admin_bot.py` / `tg_notify.py` | админка в Telegram |
| `gen_keys.py` / `manage_keys.py` | ключи |
| `.env.example` / `.env.railway.example` | шаблоны переменных |
