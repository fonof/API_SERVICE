FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY gateway.py gen_keys.py manage_keys.py tg_admin_bot.py tg_notify.py ./
COPY start_railway.sh ./
RUN chmod +x start_railway.sh

ENV HOST=0.0.0.0
ENV GATEWAY_DB=/data/users.db
ENV KEYS_DIR=/data/keys
ENV PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["./start_railway.sh"]
