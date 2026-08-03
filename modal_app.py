"""
modal_app.py — инференс на Modal.com через vLLM (OpenAI-совместимый API).

Зачем vLLM:
  - continuous batching → несколько клиентов на одном GPU
  - выше tok/s → ниже $/токен (маржа)

Деплой:
    modal deploy modal_app.py

После деплоя будет URL вида:
    https://fery-lolpy--qwen-coder-vllm-server.modal.run
В gateway.py MODAL_URL = этот URL (без /v1/... — gateway сам допишет путь).

Опционально (быстрее скачивание с HF):
    modal secret create huggingface-secret HF_TOKEN=hf_xxxx
    (секрет уже подключён через secrets=[hf_secret])
"""

from __future__ import annotations

import json
import subprocess
from typing import Any

import modal

# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------
# Dense 32B AWQ — сильнее MoE 30B (~3B active) для Agent на A100-40GB.
MODEL_NAME = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"
SERVED_MODEL_NAME = "Qwen/Qwen2.5-Coder-32B-Instruct"

# True = быстрее cold start, чуть ниже пиковый tok/s (удобно на старте продаж)
# False = полная компиляция CUDA graphs — лучше, когда есть постоянный трафик
FAST_BOOT = True

N_GPU = 1
MINUTES = 60
VLLM_PORT = 8000

# ---------------------------------------------------------------------------
# Image + Volumes (кэш весов и JIT — не качаем модель каждый cold start)
# ---------------------------------------------------------------------------
vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "vllm==0.11.0",
        # transformers 5.x ломает Qwen2Tokenizer (нет all_special_tokens_extended)
        "transformers==4.57.1",
        "huggingface-hub",
    )
    .env(
        {
            "HF_HUB_CACHE": "/root/.cache/huggingface",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_CACHE_ROOT": "/root/.cache/vllm",
        }
    )
)

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

hf_secret = modal.Secret.from_name("huggingface-secret")

app = modal.App("qwen-coder-vllm", image=vllm_image)


@app.server(
    image=vllm_image,
    gpu="A100-40GB",
    scaledown_window=10 * MINUTES,
    startup_timeout=20 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
    secrets=[hf_secret],
    port=VLLM_PORT,
    unauthenticated=True,
    target_concurrency=8,
    min_containers=0,
    max_containers=2,
)
class Server:
    """vLLM OpenAI-сервер: /v1/chat/completions, /v1/models, /health."""

    @modal.enter()
    def start(self):
        cmd = [
            "vllm",
            "serve",
            MODEL_NAME,
            "--served-model-name",
            SERVED_MODEL_NAME,
            "qwen-coder",
            # legacy Railway UPSTREAM_MODEL until Variables updated
            "Qwen/Qwen3-Coder-30B-A3B-Instruct",
            "Qwen/Qwen2.5-Coder-14B-Instruct",
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            "--host",
            "0.0.0.0",
            "--port",
            str(VLLM_PORT),
            "--dtype",
            "auto",
            "--max-model-len",
            "16384",
            "--gpu-memory-utilization",
            "0.90",
            "--enable-prefix-caching",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",  # Qwen2.5 tool calls
            "--tensor-parallel-size",
            str(N_GPU),
            "--quantization",
            "awq",
            "--trust-remote-code",
            "--uvicorn-log-level",
            "info",
        ]

        cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]

        print("Starting vLLM:", " ".join(cmd), flush=True)
        self.process = subprocess.Popen(cmd)

    @modal.exit()
    def stop(self):
        if getattr(self, "process", None) is not None:
            self.process.terminate()


@app.local_entrypoint()
async def test(test_timeout: int = 20 * MINUTES):
    """Smoke-test: modal run modal_app.py"""
    import asyncio
    import time

    import aiohttp

    url = await Server.get_url.aio()
    print(f"Server URL: {url}")

    deadline = time.time() + test_timeout
    async with aiohttp.ClientSession(base_url=url) as session:
        while time.time() < deadline:
            try:
                async with session.get("/health", timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    if resp.status == 200:
                        print("Health OK")
                        break
                    if resp.status == 503:
                        await asyncio.sleep(2)
                        continue
                    print(f"Health HTTP {resp.status}")
            except Exception as exc:
                print(f"Waiting for server: {exc}")
                await asyncio.sleep(2)
        else:
            raise SystemExit("Health check timed out")

        payload: dict[str, Any] = {
            "model": SERVED_MODEL_NAME,
            "messages": [
                {"role": "user", "content": "Write a one-line Python hello world."}
            ],
            "max_tokens": 64,
            "stream": False,
        }
        async with session.post("/v1/chat/completions", json=payload) as resp:
            body = await resp.text()
            print(f"Status {resp.status}: {body[:500]}")
