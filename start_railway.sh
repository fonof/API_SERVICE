#!/bin/sh
set -e

mkdir -p /data/keys/starter /data/keys/dev /data/keys/pro

# Telegram-бот в фоне (тот же /data → одна БД)
python tg_admin_bot.py &

# Gateway — главный процесс (Railway смотрит на него)
exec python -m uvicorn gateway:app --host 0.0.0.0 --port "${PORT:-8000}"
