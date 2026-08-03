"""
gateway.py — FastAPI-шлюз биллинга (OpenAI-совместимый API).

Запуск:
    uvicorn gateway:app --host 127.0.0.1 --port 8000

Клиенту отдаём только публичный URL (потом на VPS + домен).
MODAL_URL никогда не светится в ответах.

Cursor:
    Base URL:  http://localhost:8000/v1   (потом https://api.твой-домен.com/v1)
    API Key:   sk-... (генерируется в Telegram-боте / gen_keys.py)
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

import aiosqlite
import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

# =============================================================================
# Конфиг из .env
# =============================================================================
MODAL_URL = os.getenv(
    "MODAL_URL",
    "https://fery-lolpy--qwen-coder-vllm-server.us-east.modal.direct",
).rstrip("/")

# Внутреннее имя модели на vLLM
_UPSTREAM_DEFAULT = "Qwen/Qwen2.5-Coder-32B-Instruct"
_UPSTREAM_LEGACY = {
    "Qwen/Qwen2.5-Coder-7B-Instruct": _UPSTREAM_DEFAULT,
    "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": _UPSTREAM_DEFAULT,
    "Qwen/Qwen2.5-Coder-14B-Instruct": _UPSTREAM_DEFAULT,
    "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ": _UPSTREAM_DEFAULT,
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": _UPSTREAM_DEFAULT,
    "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8": _UPSTREAM_DEFAULT,
    "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ": _UPSTREAM_DEFAULT,
}
UPSTREAM_MODEL = _UPSTREAM_LEGACY.get(
    os.getenv("UPSTREAM_MODEL", _UPSTREAM_DEFAULT),
    os.getenv("UPSTREAM_MODEL", _UPSTREAM_DEFAULT),
)
# Публичное имя для клиентов (не светим Qwen/Modal)
PUBLIC_MODEL = os.getenv("PUBLIC_MODEL", "coder-v1")

DB_PATH = os.getenv("GATEWAY_DB", "users.db")
ADMIN_SECRET = os.getenv("ADMIN_SECRET", "change-me-admin-secret")

MODAL_TIMEOUT_SEC = float(os.getenv("MODAL_TIMEOUT_SEC", "600"))
COLD_START_RETRIES = int(os.getenv("COLD_START_RETRIES", "60"))
COLD_START_SLEEP_SEC = float(os.getenv("COLD_START_SLEEP_SEC", "5"))
COLD_START_STATUS = os.getenv(
    "COLD_START_STATUS",
    "⏳ Холодный старт: загружаю модель в GPU-память (обычно 30–90 сек). Подождите…\n\n",
)
COLD_START_READY = os.getenv(
    "COLD_START_READY",
    "✅ Модель загружена, генерирую ответ…\n\n",
)

# Пакеты: токены + срок с первого запроса
# Квоты подогнаны под замер Modal (~$4.5 / 1M клиентских токенов при L4).
PACKS: Dict[str, Dict[str, int]] = {
    "starter": {"token_quota": 500_000, "valid_days": 14},
    "dev": {"token_quota": 2_000_000, "valid_days": 20},
    "pro": {"token_quota": 6_000_000, "valid_days": 30},
}

# Множитель списания с квоты клиента (себестоимость Modal = реальные токены).
# 1.0 = 1:1, 1.25 = +25% к расходу квоты, 1.5 = +50%.
# Задаётся также через env: BILLING_MULTIPLIER=1.3
BILLING_MULTIPLIER = float(os.getenv("BILLING_MULTIPLIER", "1.25"))


def billable_tokens(prompt_tokens: int, completion_tokens: int) -> int:
    """Сколько токенов списать с ключа клиента (с наценкой)."""
    raw = max(0, int(prompt_tokens)) + max(0, int(completion_tokens))
    billed = int(raw * BILLING_MULTIPLIER + 0.999)  # округление вверх
    return max(1, billed) if raw > 0 else 0

KEYS_DIR = os.getenv("KEYS_DIR", os.path.join(os.path.dirname(__file__) or ".", "keys"))


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def parse_iso(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


MSK = timezone(timedelta(hours=3))


def format_msk(value: Optional[str], fmt: str = "%d.%m.%Y %H:%M") -> str:
    """ISO-дату → строка по Москве. Пустое → '—'."""
    dt = parse_iso(value)
    if dt is None:
        return "—"
    return dt.astimezone(MSK).strftime(fmt)


def format_days_left(days: Optional[float]) -> str:
    if days is None:
        return "не начата"
    if days <= 0:
        return "истекла"
    total_hours = int(days * 24)
    whole = total_hours // 24
    hours = total_hours % 24
    if whole <= 0:
        return f"{max(hours, 1)} ч"
    if hours <= 0:
        return f"{whole} дн."
    return f"{whole} дн. {hours} ч"


def modal_chat_url() -> str:
    return f"{MODAL_URL}/v1/chat/completions"


def public_error(status: int, message: str, err_type: str = "invalid_request_error") -> HTTPException:
    """Ошибки без утечек инфраструктуры."""
    return HTTPException(
        status_code=status,
        detail={"error": {"message": message, "type": err_type, "code": status}},
    )


def sanitize_upstream_payload(data: Any) -> Any:
    """Прячет upstream-имя модели и лишние поля от клиента."""
    if not isinstance(data, dict):
        return data
    out = dict(data)
    if "model" in out:
        out["model"] = PUBLIC_MODEL
    out.pop("prompt_logprobs", None)
    choices = out.get("choices")
    if isinstance(choices, list):
        cleaned = []
        for ch in choices:
            if not isinstance(ch, dict):
                cleaned.append(ch)
                continue
            c = dict(ch)
            for key in ("message", "delta"):
                msg = c.get(key)
                if isinstance(msg, dict):
                    m = dict(msg)
                    m.pop("reasoning_content", None)
                    if m.get("tool_calls") == []:
                        m.pop("tool_calls", None)
                    c[key] = m
            c.pop("stop_reason", None)
            cleaned.append(c)
        out["choices"] = cleaned
    return out


# Поля, которые понимает vLLM chat/completions (остальное от Cursor/Responses отбрасываем).
_CHAT_FORWARD_KEYS = {
    "messages",
    "model",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "stream",
    "presence_penalty",
    "frequency_penalty",
    "n",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "user",
    "seed",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "stream_options",
}


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if part.get("type") in ("text", "input_text", "output_text"):
                    parts.append(str(part.get("text") or ""))
                elif "text" in part:
                    parts.append(str(part["text"]))
                elif "content" in part and isinstance(part["content"], str):
                    parts.append(part["content"])
        return "".join(parts)
    return str(content)


def normalize_tools(tools: Any) -> Optional[List[Dict[str, Any]]]:
    """Cursor/Responses иногда шлёт «плоские» tools — vLLM ждёт OpenAI nested."""
    if not isinstance(tools, list) or not tools:
        return None
    out: List[Dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = dict(t["function"])
            if "parameters" not in fn and "input_schema" in fn:
                fn["parameters"] = fn.pop("input_schema")
            if "parameters" not in fn:
                fn["parameters"] = {"type": "object", "properties": {}}
            out.append({"type": "function", "function": fn})
            continue
        name = t.get("name")
        if t.get("type") == "function" and name:
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": t.get("description") or "",
                        "parameters": t.get("parameters")
                        or t.get("input_schema")
                        or {"type": "object", "properties": {}},
                    },
                }
            )
            continue
        if name and ("parameters" in t or "input_schema" in t or "description" in t):
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": t.get("description") or "",
                        "parameters": t.get("parameters")
                        or t.get("input_schema")
                        or {"type": "object", "properties": {}},
                    },
                }
            )
    return out or None


def slim_tools_for_context(tools: List[Dict[str, Any]], *, max_tools: int = 24) -> List[Dict[str, Any]]:
    """Cursor Agent шлёт огромные JSON Schema — 8k/16k контекст лопается → 502 → 'rate limit' в UI."""
    slimmed: List[Dict[str, Any]] = []
    for t in tools[:max_tools]:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "")[:64]
        if not name:
            continue
        desc = str(fn.get("description") or "")[:180]
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props_in = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        props_out: Dict[str, Any] = {}
        for i, (pkey, pval) in enumerate(props_in.items()):
            if i >= 8:
                break
            if isinstance(pval, dict):
                props_out[str(pkey)[:40]] = {
                    "type": pval.get("type") or "string",
                    "description": str(pval.get("description") or "")[:80],
                }
            else:
                props_out[str(pkey)[:40]] = {"type": "string"}
        required = params.get("required") if isinstance(params.get("required"), list) else []
        required = [str(x)[:40] for x in required[:8] if str(x)[:40] in props_out]
        slimmed.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": props_out,
                        **({"required": required} if required else {}),
                    },
                },
            }
        )
    return slimmed


def normalize_messages(messages: Any) -> List[Dict[str, Any]]:
    if not isinstance(messages, list):
        return []
    out: List[Dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        msg: Dict[str, Any] = {"role": role}
        if "content" in m:
            content = m["content"]
            # tool/assistant могут нести structured content — строки ок для vLLM
            if isinstance(content, list):
                msg["content"] = _flatten_content(content)
            else:
                msg["content"] = content
        if role == "assistant" and m.get("tool_calls"):
            msg["tool_calls"] = m["tool_calls"]
            if msg.get("content") is None:
                msg["content"] = None
        if role == "tool":
            if m.get("tool_call_id"):
                msg["tool_call_id"] = m["tool_call_id"]
            if m.get("name"):
                msg["name"] = m["name"]
        if role == "function" and m.get("name"):
            msg["name"] = m["name"]
        out.append(msg)
    return out


def responses_input_to_messages(inp: Any) -> List[Dict[str, Any]]:
    """Cursor Agent часто шлёт Responses API (`input`) вместо `messages`."""
    if isinstance(inp, str):
        return [{"role": "user", "content": inp}]
    if not isinstance(inp, list):
        return []
    messages: List[Dict[str, Any]] = []
    for item in inp:
        if isinstance(item, str):
            messages.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            continue
        if "role" in item:
            messages.append(
                {
                    "role": str(item.get("role") or "user"),
                    "content": _flatten_content(item.get("content")),
                }
            )
            continue
        typ = str(item.get("type") or "")
        if typ in ("input_text", "text", "output_text"):
            messages.append({"role": "user", "content": str(item.get("text") or "")})
        elif typ == "message":
            messages.append(
                {
                    "role": str(item.get("role") or "user"),
                    "content": _flatten_content(item.get("content")),
                }
            )
        elif typ == "function_call_output":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(item.get("call_id") or item.get("id") or ""),
                    "content": str(item.get("output") or ""),
                }
            )
    return [m for m in messages if m.get("content") or m.get("role") == "tool"]


def normalize_chat_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Приводит тело Cursor/OpenAI к чистому chat/completions для vLLM."""
    p = dict(payload)
    msgs = p.get("messages")
    if not isinstance(msgs, list) or not msgs:
        converted = responses_input_to_messages(p.get("input"))
        if converted:
            p["messages"] = converted
    if isinstance(p.get("messages"), list):
        p["messages"] = normalize_messages(p["messages"])
        # Язык ответа = язык пользователя (Qwen иначе часто отвечает EN)
        p["messages"] = inject_system_nudge(p["messages"], _LANGUAGE_NUDGE)
        if _last_user_is_russian(p["messages"]):
            # Поздняя жёсткая инструкция — модели чаще слушаются хвост контекста
            p["messages"] = list(p["messages"]) + [
                {
                    "role": "system",
                    "content": (
                        "Отвечай СТРОГО на русском языке. "
                        "Весь текст пользователю — только по-русски, без английского."
                    ),
                }
            ]
    if "max_tokens" not in p:
        for alt in ("max_output_tokens", "max_completion_tokens"):
            if p.get(alt) is not None:
                p["max_tokens"] = p[alt]
                break
    tools = normalize_tools(p.get("tools"))
    if tools:
        p["tools"] = slim_tools_for_context(tools)
        if not p.get("tool_choice"):
            p["tool_choice"] = "auto"
        # Пользователь явно просит выполнить → НЕ required:
        # на 7B required плодит мусорные Shell («Этот», голый python).
        if isinstance(p.get("messages"), list):
            p["messages"] = inject_tool_system_nudge(p["messages"])
            if _user_wants_file_list(p["messages"]):
                p["messages"] = list(p["messages"]) + [
                    {
                        "role": "system",
                        "content": (
                            "Сейчас вызови инструмент Glob (или Shell dir) — "
                            "НЕ отвечай текстом «не могу смотреть файлы». "
                            "Сначала tool_call, потом анализ."
                        ),
                    }
                ]
    else:
        p.pop("tools", None)
        p.pop("tool_choice", None)
    return {k: v for k, v in p.items() if k in _CHAT_FORWARD_KEYS}


_TOOL_XML_RE = re.compile(
    r"<(?:tool_call|response|function_call|tool_request)>\s*(.*?)\s*</(?:tool_call|response|function_call|tool_request)>",
    re.DOTALL | re.IGNORECASE,
)
_JSON_FENCE_RE = re.compile(r"```(?:json|powershell|bash|shell|zsh)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _parse_tool_json_blob(blob: str) -> Optional[Dict[str, Any]]:
    text = (blob or "").strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            return obj[0]
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _extract_json_objects_from_content(content: str) -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    for match in _JSON_FENCE_RE.finditer(content):
        obj = _parse_tool_json_blob(match.group(1))
        if obj:
            found.append(obj)
    if not found:
        obj = _parse_tool_json_blob(content)
        if obj:
            found.append(obj)
    # несколько {...} подряд
    if not found:
        for match in re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", content, re.DOTALL):
            obj = _parse_tool_json_blob(match.group(0))
            if obj and obj not in found:
                found.append(obj)
    return found


def _match_tool_name(args: Dict[str, Any], tools: Optional[List[Dict[str, Any]]]) -> Optional[str]:
    if not tools:
        return None
    keys = {str(k) for k in args.keys()}
    best_name: Optional[str] = None
    best_score = 0
    names: List[str] = []
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "")
        if not name:
            continue
        names.append(name)
        props = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        prop_keys = set((props.get("properties") or {}).keys()) if isinstance(props.get("properties"), dict) else set()
        score = len(keys & {str(x) for x in prop_keys})
        if score > best_score:
            best_score = score
            best_name = name
    if best_score >= 1:
        return best_name
    # эвристики Cursor
    if "command" in keys:
        for n in names:
            nl = n.lower()
            if nl in ("shell", "bash", "run_terminal_cmd") or "shell" in nl:
                return n
    if "glob_pattern" in keys or ("target_directory" in keys and "glob" in " ".join(names).lower()):
        for n in names:
            if "glob" in n.lower():
                return n
    if "pattern" in keys and ("path" in keys or "glob" in keys):
        for n in names:
            if "grep" in n.lower():
                return n
    if "path" in keys and ("offset" in keys or "limit" in keys or len(keys) == 1):
        for n in names:
            if n.lower() == "read" or n.lower().endswith("_read"):
                return n
    return None


def _make_tool_call(name: str, args: Any) -> Dict[str, Any]:
    args_s = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args)
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": str(name), "arguments": args_s},
    }


def _find_shell_tool_name(tools: Optional[List[Dict[str, Any]]]) -> Optional[str]:
    if not tools:
        return None
    names: List[str] = []
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.append(str(fn["name"]))
    for n in names:
        if n.lower() in ("shell", "bash", "run_terminal_cmd", "terminal"):
            return n
    for n in names:
        nl = n.lower()
        if "shell" in nl or "terminal" in nl or "bash" in nl or "cmd" in nl:
            return n
    return None


_SHELL_FENCE_RE = re.compile(
    r"```(?:powershell|bash|shell|zsh|cmd|console|pwsh)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
# Иногда модель пишет одну строку `dir ...` без нормального fence
_SHELL_INLINE_RE = re.compile(
    r"(?:^|\n)\s*(?:`{1,3})?(?:powershell|bash|shell)?\s*\n?\s*"
    r"((?:dir|ls|Get-ChildItem|pwd|python|git|npm|pip|rg|curl)\b[^\n`]*)"
    r"\s*(?:`{1,3})?",
    re.IGNORECASE,
)
_DELEGATE_SHELL_RE = re.compile(
    r"(run the following|выполните|запустите|в powershell|in powershell|"
    r"you can run|следующ(ую|ей) команд|сам не могу|run this)",
    re.IGNORECASE,
)
_SHELL_CMD_HINT_RE = re.compile(
    r"^(dir|ls|Get-ChildItem|pwd|cd|type|cat|python|py|python3|pip|npm|npx|git|curl|rg|findstr|echo)\b",
    re.IGNORECASE,
)
_BARE_PYTHON_RE = re.compile(r"^(python|py|python3)(\.exe)?\s*$", re.IGNORECASE)


def _is_valid_shell_command(cmd: str) -> bool:
    """Отсекает мусор вроде «Этот…» / «Сохраните…» и голый `python` (REPL)."""
    c = (cmd or "").strip().strip("`")
    if not c or len(c) > 500:
        return False
    # Кириллица в «команде» без валидного старта = проза модели, не shell
    if re.search(r"[А-Яа-яЁё]", c) and not _SHELL_CMD_HINT_RE.match(c):
        return False
    if re.match(
        r"^(Этот|Сохраните|Конечно|Извините|Готово|Добавьте|Выполните|Запустите)\b",
        c,
        re.IGNORECASE,
    ):
        return False
    # Интерактивный REPL — источник пустых/сломанных шагов в Cursor
    if _BARE_PYTHON_RE.match(c):
        return False
    return bool(_SHELL_CMD_HINT_RE.match(c) or c.startswith(".\\") or c.startswith("./"))


def _normalize_shell_command(cmd: str) -> Optional[str]:
    c = (cmd or "").strip().strip("`")
    if not _is_valid_shell_command(c):
        return None
    return c


def _extract_shell_commands_from_content(content: str) -> List[str]:
    cmds: List[str] = []
    text = content or ""
    for match in _SHELL_FENCE_RE.finditer(text):
        body = (match.group(1) or "").strip()
        if not body or body.lstrip().startswith("{"):
            continue
        lines = [
            ln.strip()
            for ln in body.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if not lines or len(lines) > 12:
            continue
        candidate = "\n".join(lines)
        norm = _normalize_shell_command(candidate.splitlines()[0]) if candidate else None
        # многострочный скрипт — только если первая строка валидна
        if norm:
            cmds.append(candidate if _is_valid_shell_command(lines[0]) else norm)
    if not cmds:
        for match in _SHELL_INLINE_RE.finditer(text):
            cmd = _normalize_shell_command((match.group(1) or "").strip())
            if cmd and cmd not in cmds:
                cmds.append(cmd)
    if not cmds:
        for ln in text.splitlines():
            cmd = _normalize_shell_command(ln.strip().strip("`"))
            if cmd:
                cmds.append(cmd)
                break
    return cmds


def _parse_tool_args(args_raw: Any) -> Dict[str, Any]:
    if isinstance(args_raw, dict):
        return args_raw
    if not isinstance(args_raw, str):
        return {}
    s = args_raw.strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {"command": s}
    except json.JSONDecodeError:
        return {"command": s}


def sanitize_message_tool_calls(
    message: Dict[str, Any],
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Выкидывает битые Shell tool_calls (русский текст / голый python)."""
    msg = dict(message)
    tcs = msg.get("tool_calls")
    if not isinstance(tcs, list) or not tcs:
        return msg
    cleaned: List[Dict[str, Any]] = []
    dropped = False
    for tc in tcs:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or "")
        nl = name.lower()
        args = _parse_tool_args(fn.get("arguments"))
        if "shell" in nl or nl in ("bash", "run_terminal_cmd", "terminal"):
            cmd = str(args.get("command") or "")
            norm = _normalize_shell_command(cmd)
            if not norm:
                dropped = True
                continue
            fn = dict(fn)
            fn["arguments"] = json.dumps({**args, "command": norm}, ensure_ascii=False)
            tc = dict(tc)
            tc["function"] = fn
        cleaned.append(tc)
    if cleaned:
        msg["tool_calls"] = cleaned
    else:
        msg.pop("tool_calls", None)
        if dropped and not (msg.get("content") or "").strip():
            msg["content"] = (
                "Остановил некорректные команды терминала "
                "(нельзя запускать русский текст или голый `python` без скрипта). "
                "Сначала сохраните файл через Write, затем выполните "
                "`python путь\\к\\файлу.py`."
            )
    return msg


def coerce_assistant_tool_calls(
    message: Dict[str, Any],
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Qwen часто печатает args/команды в markdown — превращаем в OpenAI tool_calls."""
    msg = dict(message)
    existing = msg.get("tool_calls")
    if isinstance(existing, list) and existing:
        return sanitize_message_tool_calls(msg, tools=tools)
    content = msg.get("content")
    if not isinstance(content, str) or not content.strip():
        return msg

    calls: List[Dict[str, Any]] = []

    for match in _TOOL_XML_RE.finditer(content):
        obj = _parse_tool_json_blob(match.group(1))
        if not obj:
            continue
        name = obj.get("name") or (obj.get("function") or {}).get("name")
        args = (
            obj.get("arguments")
            or obj.get("parameters")
            or (obj.get("function") or {}).get("arguments")
            or {}
        )
        if not name:
            name = _match_tool_name(args if isinstance(args, dict) else {}, tools)
        if not name:
            continue
        calls.append(_make_tool_call(str(name), args))

    if not calls:
        for obj in _extract_json_objects_from_content(content):
            name = obj.get("name") or (obj.get("function") or {}).get("name")
            if name and ("arguments" in obj or "parameters" in obj or "function" in obj):
                args = (
                    obj.get("arguments")
                    or obj.get("parameters")
                    or (obj.get("function") or {}).get("arguments")
                    or {}
                )
                calls.append(_make_tool_call(str(name), args))
                continue
            name = _match_tool_name(obj, tools)
            if name:
                calls.append(_make_tool_call(name, obj))

    # «Запустите в PowerShell: ``` dir ... ```» → реальный Shell tool_call
    if not calls:
        shell_name = _find_shell_tool_name(tools)
        cmds = _extract_shell_commands_from_content(content)
        if shell_name and cmds:
            wants_delegate = bool(_DELEGATE_SHELL_RE.search(content))
            looks_cmd = any(_is_valid_shell_command(c.splitlines()[0]) for c in cmds)
            if wants_delegate or looks_cmd:
                norm = _normalize_shell_command(cmds[0].splitlines()[0])
                if norm:
                    # для однострочных — norm; для скриптов с валидной 1-й строкой — целиком
                    command = cmds[0] if _is_valid_shell_command(cmds[0].splitlines()[0]) and "\n" in cmds[0] else norm
                    calls.append(_make_tool_call(shell_name, {"command": command}))

    if calls:
        msg["tool_calls"] = calls
        msg["content"] = None
    return sanitize_message_tool_calls(msg, tools=tools)


def _find_tool_by_keywords(
    tools: Optional[List[Dict[str, Any]]], *keywords: str
) -> Optional[str]:
    if not tools:
        return None
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "")
        nl = name.lower()
        if any(k in nl for k in keywords):
            return name
    return None


_GLOB_ASSIGN_RE = re.compile(
    r"glob_pattern\s*[:=]\s*[\"']([^\"'\n]+)[\"']",
    re.IGNORECASE,
)
_FILE_LIST_USER_RE = re.compile(
    r"("
    r"какие\s+файлы|список\s+файл|список\s+директори|содержим(ое|ое\s+папк)|"
    r"структур[аы]\s+(файл|проект|папк|директори)|"
    r"what\s+files|list\s+(the\s+)?files|list\s+dir|tree\b|"
    r"покажи\s+(все\s+)?файл|files?\s+are\s+there"
    r")",
    re.IGNORECASE,
)
_FILE_LIST_ONLY_RE = re.compile(
    r"("
    r"какие\s+файлы|список\s+файл|what\s+files|list\s+(the\s+)?files|"
    r"какие\s+есть\s+файл|покажи\s+(все\s+)?файл|files?\s+are\s+there|"
    r"структур[аы]\s+(файл|папк|директори)"
    r")",
    re.IGNORECASE,
)
_PROJECT_OVERVIEW_RE = re.compile(
    r"("
    r"о\s+ч[её]м\s+(мой\s+)?проект|как\s+работает\s+(мой\s+)?проект|"
    r"что\s+за\s+проект|что\s+я\s+делаю|"
    r"about\s+(my\s+)?project|how\s+(does\s+it|it)\s+work|explain\s+(the\s+)?project"
    r")",
    re.IGNORECASE,
)
# «изучи gateway / прочитай X.py / что умеет файл»
_STUDY_FILE_RE = re.compile(
    r"(?:изучи|прочитай|открой|покажи\s+код|разбер[иь]|объясни)\s+"
    r"(?:файл\s+)?[`'\"]?([A-Za-z0-9_.\-]+\.(?:py|md|toml|txt|sh|json|yml|yaml))[`'\"]?"
    r"|"
    r"(?:изучи|прочитай|открой|разбер[иь])\s+(?:файл\s+)?[`'\"]?([A-Za-z0-9_.\-]+)[`'\"]?"
    r"|"
    r"([A-Za-z0-9_.\-]+\.(?:py|md|toml|txt|sh|json))\s*,?\s*что\s+он\s+умеет",
    re.IGNORECASE,
)
# Модель часто врёт «не могу смотреть файлы» вместо tool_call
_ASSISTANT_CAPABILITY_REFUSAL_RE = re.compile(
    r"("
    r"не\s+могу\s+(просматривать|анализировать|открывать|читать|смотреть)|"
    r"предоставьте\s+(список|файлы)|"
    r"на\s+вашем\s+компьютере|"
    r"не\s+имею\s+доступа|"
    r"cannot\s+(view|access|browse|read|analyze)|"
    r"don'?t\s+have\s+access|"
    r"provide\s+(a\s+)?(list|files)|"
    r"through\s+our\s+communication"
    r")",
    re.IGNORECASE,
)


def _user_last_text(messages: Optional[List[Dict[str, Any]]]) -> str:
    if not messages:
        return ""
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            return str(m.get("content") or "")
    return ""


def _user_wants_file_list(messages: Optional[List[Dict[str, Any]]]) -> bool:
    return bool(_FILE_LIST_USER_RE.search(_user_last_text(messages)))


def _user_wants_file_list_only(messages: Optional[List[Dict[str, Any]]]) -> bool:
    text = _user_last_text(messages)
    if not text or _extract_study_file(text):
        return False
    return bool(_FILE_LIST_ONLY_RE.search(text))


def _user_wants_project_overview(messages: Optional[List[Dict[str, Any]]]) -> bool:
    text = _user_last_text(messages)
    if not text or _extract_study_file(text):
        return False
    return bool(_PROJECT_OVERVIEW_RE.search(text))


def _extract_study_file(text: str) -> Optional[str]:
    """Имя файла, который пользователь просит изучить/объяснить."""
    if not text:
        return None
    m = _STUDY_FILE_RE.search(text)
    if not m:
        # «изучи gateway файл» без расширения
        m2 = re.search(
            r"(?:изучи|прочитай|открой|разбер[иь])\s+(?:файл\s+)?[`'\"]?([A-Za-z0-9_.\-]+)[`'\"]?(?:\s+файл)?",
            text,
            re.IGNORECASE,
        )
        if not m2:
            return None
        name = m2.group(1)
        if "." not in name:
            name = f"{name}.py"
        return name
    for g in m.groups():
        if g:
            name = g
            if "." not in name:
                name = f"{name}.py"
            return name
    return None


def _user_wants_study_file(messages: Optional[List[Dict[str, Any]]]) -> Optional[str]:
    return _extract_study_file(_user_last_text(messages))


def _assistant_refuses_files(content: str) -> bool:
    return bool(_ASSISTANT_CAPABILITY_REFUSAL_RE.search(content or ""))


def _count_named_tool_calls(messages: Optional[List[Dict[str, Any]]], *keywords: str) -> int:
    n = 0
    for m in messages or []:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            name = str(fn.get("name") or "").lower()
            if any(k in name for k in keywords):
                n += 1
    return n


def _tool_call_sig(tc: Dict[str, Any]) -> str:
    """Сигнатура для дедупа: Read по path, Shell dir → один ключ."""
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    name = str(fn.get("name") or "").lower()
    raw = fn.get("arguments") or ""
    try:
        args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
    except Exception:
        args = {}
    if not isinstance(args, dict):
        args = {}
    if "read" in name:
        path = str(args.get("path") or args.get("target_file") or args.get("file") or "").lower()
        return f"read|{path}"
    if "glob" in name:
        return f"glob|{str(args.get('glob_pattern') or '').lower()}"
    if "shell" in name or name.endswith("bash") or "command" in name:
        cmd = str(args.get("command") or args.get("cmd") or "").lower()
        if any(x in cmd for x in ("dir", "get-childitem", "ls ", "ls\n", "ls -", "tree")):
            return "shell|listdir"
        return f"shell|{cmd[:100]}"
    return f"{name}|{raw}"


def _answer_from_listing(
    choice: Dict[str, Any],
    messages: Optional[List[Dict[str, Any]]],
    *,
    note: str = "",
) -> Dict[str, Any]:
    ru = _last_user_is_russian(messages)
    listing = _last_tool_result_text(messages, limit=2500)
    paths = _pick_key_files_from_listing(messages, limit=12)
    msg = dict(choice.get("message") or {})
    msg.pop("tool_calls", None)
    if ru:
        head = note or "По проекту (по результатам поиска, без лишних Read):\n\n"
        body = listing or ("Файлы: " + ", ".join(paths) if paths else "Список файлов пуст.")
        if _user_wants_project_overview(messages) and paths:
            head = (
                "Кратко: это API-сервис (gateway + Modal/vLLM + биллинг). "
                "Ниже список файлов из инструментов — без повторного чтения всего кода.\n\n"
            )
        msg["content"] = head + body
    else:
        msg["content"] = (note or "Project files from tools:\n\n") + (
            listing or (", ".join(paths) if paths else "Empty listing.")
        )
    choice = dict(choice)
    choice["message"] = msg
    choice["finish_reason"] = "stop"
    return choice


def apply_tool_coercion(
    data: Dict[str, Any],
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    out = dict(data)
    choices = out.get("choices")
    if not isinstance(choices, list):
        return out
    new_choices: List[Any] = []
    for ch in choices:
        if not isinstance(ch, dict):
            new_choices.append(ch)
            continue
        c = dict(ch)
        if isinstance(c.get("message"), dict):
            c["message"] = coerce_assistant_tool_calls(c["message"], tools=tools)
            c["message"] = sanitize_message_tool_calls(c["message"], tools=tools)
            c["message"] = clamp_read_tool_calls(c["message"])
            if c["message"].get("tool_calls"):
                c["finish_reason"] = "tool_calls"
            elif c.get("finish_reason") == "tool_calls":
                c["finish_reason"] = "stop"
        new_choices.append(c)
    out["choices"] = new_choices
    return out


def _already_have_file_listing(messages: Optional[List[Dict[str, Any]]]) -> bool:
    """Уже был Glob/dir — не путать с Grep (там тоже бывает gateway.py в выдаче)."""
    if not messages:
        return False
    for m in messages:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = str(fn.get("name") or "").lower()
                args = str(fn.get("arguments") or "").lower()
                if "glob" in name:
                    return True
                if "shell" in name and any(
                    x in args for x in ("dir", "get-childitem", "ls ", '"ls"', "'ls'")
                ):
                    return True
        # tool-результат только если это явный listing (много коротких имён файлов)
        if m.get("role") == "tool":
            content = str(m.get("content") or "")
            if "Result of search" in content or ".git/objects" in content:
                # Grep/search dump — НЕ считаем file listing для политики
                continue
            lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
            if len(lines) >= 5 and sum(1 for ln in lines if ln.endswith((".py", ".md", ".toml", ".txt", ".sh")) or "/" not in ln[:20]) >= 4:
                if "def " not in content[:500] and "import " not in content[:500]:
                    return True
    return False


_KEY_FILE_PRIORITY = (
    # маленькие/обзорные первыми — НЕ gateway.py целиком (жрёт квоту)
    "modal_app.py",
    "requirements.txt",
    "Dockerfile",
    "railway.toml",
    "start_railway.sh",
    "tg_admin_bot.py",
    "gateway.py",
    "README.md",
    "readme.md",
    ".env.example",
    ".env.railway.example",
)

_SECRET_PATH_RE = re.compile(
    r"(^|[/\\])(\.env)($|\.[^/\\]+)$|(^|[/\\])users\.db$|(^|[/\\])secrets?([/\\]|$)",
    re.IGNORECASE,
)
_LARGE_SOURCE_RE = re.compile(r"\.(py|ts|tsx|js|jsx|go|rs|java|cpp|c|h)$", re.IGNORECASE)


def _read_args_for_path(path: str, *, study: bool = False) -> Dict[str, Any]:
    """Read с limit — иначе Agent затягивает весь gateway.py в контекст."""
    name = path.replace("\\", "/").split("/")[-1].lower()
    if study:
        # обзор одного файла: больше строк, но не весь 2.6k
        if name == "gateway.py":
            return {"path": path, "limit": 200}
        return {"path": path, "limit": 150}
    if name in ("requirements.txt", "dockerfile", "railway.toml") or name.endswith(
        (".toml", ".sh", ".md", ".example")
    ):
        return {"path": path, "limit": 60}
    if name == "gateway.py":
        return {"path": path, "limit": 80}
    if _LARGE_SOURCE_RE.search(name):
        return {"path": path, "limit": 100}
    return {"path": path, "limit": 80}


def clamp_read_tool_calls(msg: Dict[str, Any]) -> Dict[str, Any]:
    """
    - не читаем .env / users.db (секреты)
    - на большие исходники всегда ставим limit
    """
    tcs = msg.get("tool_calls")
    if not isinstance(tcs, list) or not tcs:
        return msg
    cleaned: List[Dict[str, Any]] = []
    for tc in tcs:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or "")
        if "read" not in name.lower():
            cleaned.append(tc)
            continue
        raw_args = fn.get("arguments")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
        except Exception:
            args = {}
        if not isinstance(args, dict):
            args = {}
        path = str(args.get("path") or args.get("target_file") or args.get("file") or "")
        if not path:
            continue
        if _SECRET_PATH_RE.search(path.replace("\\", "/")) or path.replace("\\", "/").endswith(
            "/.env"
        ) or path.endswith(".env"):
            # подмена на пример без секретов
            cleaned.append(
                _make_tool_call(
                    name,
                    {"path": ".env.example", "limit": 40},
                )
            )
            continue
        if args.get("limit") is None and args.get("offset") is None:
            args = _read_args_for_path(path)
        else:
            # даже с limit не даём гигантские куски
            try:
                lim = int(args.get("limit") or 0)
            except Exception:
                lim = 0
            if lim <= 0 or lim > 120:
                args = {**args, "path": path, "limit": 100}
            else:
                args = {**args, "path": path}
        cleaned.append(_make_tool_call(name, args))
    out = dict(msg)
    if cleaned:
        out["tool_calls"] = cleaned
    else:
        out.pop("tool_calls", None)
    return out


_ASSISTANT_DODGE_RE = re.compile(
    r"("
    r"уже\s+предоставили|"
    r"already\s+provided|"
    r"конкретн(ые|ый|ого)\s+(задач|вопрос)|"
    r"дайте\s+мне\s+знать|"
    r"let\s+me\s+know|"
    r"если\s+у\s+вас\s+есть\s+какие|"
    r"могу\s+помочь\s+вам\s+проанализировать"
    r")",
    re.IGNORECASE,
)


def _already_have_file_read(messages: Optional[List[Dict[str, Any]]]) -> bool:
    if not messages:
        return False
    for m in messages:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = str(fn.get("name") or "").lower()
                if name == "read" or name.endswith(".read") or "read_file" in name:
                    return True
        if m.get("role") == "tool":
            content = str(m.get("content") or "")
            # типичное содержимое исходника после Read
            if len(content) > 400 and (
                "def " in content
                or "import " in content
                or "from __future__" in content
                or "MODAL_URL" in content
            ):
                return True
    return False


def _pick_key_files_from_listing(
    messages: Optional[List[Dict[str, Any]]], *, limit: int = 3
) -> List[str]:
    """Достаёт пути ключевых файлов из результата Glob/dir."""
    blob = ""
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "tool":
            blob = str(m.get("content") or "")
            if blob.strip():
                break
    if not blob:
        return list(_KEY_FILE_PRIORITY[:limit])

    found: List[str] = []
    lower_blob = blob.lower()
    for name in _KEY_FILE_PRIORITY:
        # путь может быть с префиксом ./ или полным
        if name.lower() in lower_blob:
            # попробуем вытащить полную строку пути
            for line in blob.splitlines():
                if name.lower() in line.lower() and not line.strip().startswith("#"):
                    path = line.strip().strip("-*• ").split()[0].strip("`'\"")
                    if name.split("/")[-1].lower() in path.lower():
                        found.append(path if path.endswith(name.split("/")[-1]) or name in path else name)
                        break
            else:
                found.append(name)
        if len(found) >= limit:
            break
    if not found:
        # fallback: первые .py/.md из listing
        for line in blob.splitlines():
            s = line.strip().strip("-*• ").split()[0].strip("`'\"") if line.strip() else ""
            if s.endswith((".py", ".md", ".toml")) and "node_modules" not in s and ".git" not in s:
                base = s.replace("\\", "/").split("/")[-1].lower()
                if base in (".env", "users.db") or base.startswith(".env."):
                    continue
                found.append(s)
            if len(found) >= limit:
                break
    return found[:limit] or list(_KEY_FILE_PRIORITY[:limit])


def _assistant_dodges_analysis(content: str) -> bool:
    text = (content or "").strip()
    if not text:
        return True
    if _ASSISTANT_DODGE_RE.search(text):
        return True
    # короткий ответ без сути проекта
    if len(text) < 220 and not re.search(
        r"(gateway|modal|vllm|billing|api|railway|openai|токен|ключ)",
        text,
        re.IGNORECASE,
    ):
        return True
    return False


def truncate_messages_for_context(
    messages: List[Dict[str, Any]], *, max_tool_chars: int = 1800
) -> List[Dict[str, Any]]:
    """Режет огромные tool-результаты, иначе Modal падает / сжигает квоту."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        msg = dict(m)
        if msg.get("role") == "tool":
            content = str(msg.get("content") or "")
            if len(content) > max_tool_chars:
                msg["content"] = content[:max_tool_chars] + "\n...[truncated for context]"
        elif msg.get("role") == "system":
            content = str(msg.get("content") or "")
            if len(content) > 4000:
                msg["content"] = content[:4000] + "\n...[truncated]"
        out.append(msg)
    # если всё ещё слишком жирно — оставляем system + хвост
    total = sum(len(str(x.get("content") or "")) for x in out)
    if total > 28000 and len(out) > 6:
        head = [out[0]] if out and out[0].get("role") == "system" else []
        out = head + out[-(8 if head else 10) :]
    return out


def _count_tool_bearing_assistant_turns(messages: Optional[List[Dict[str, Any]]]) -> int:
    n = 0
    for m in messages or []:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            n += 1
    return n


# Глобальный бюджет tools на цепочку после последнего user (все задачи, не только «файлы»)
_MAX_TOOL_ASSISTANT_TURNS = 5
_MAX_READ_CALLS = 3


def _answer_tool_budget_exceeded(
    choice: Dict[str, Any],
    messages: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    ru = _last_user_is_russian(messages)
    prev = _last_tool_result_text(messages, limit=2000)
    msg = dict(choice.get("message") or {})
    msg.pop("tool_calls", None)
    if ru:
        text = (
            "Дальше инструменты остановлены (лимит tool-раундов, защита квоты).\n"
            "Ниже — то, что уже собрали; продолжай с этим или уточни задачу.\n\n"
        )
        text += prev or "Результатов tools пока нет — сформулируй вопрос конкретнее."
    else:
        text = (
            "Further tool calls stopped (tool-round budget exceeded).\n\n"
            + (prev or "No tool results yet — please narrow the task.")
        )
    msg["content"] = text
    choice = dict(choice)
    choice["message"] = msg
    choice["finish_reason"] = "stop"
    return choice


def finalize_assistant_tools(
    data: Dict[str, Any],
    tools: Optional[List[Dict[str, Any]]],
    messages: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Tool policy для Cursor Agent (экономия токенов):
    - глобальный бюджет: max 5 tool-раундов / max 3 Read на цепочку
    - «какие файлы» → один Glob/dir, потом сразу ответ, без Read
    - «о чём проект» → Glob + максимум 1 короткий Read
    """
    out = apply_tool_coercion(data, tools=tools)
    try:
        choices = out.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return break_duplicate_tool_loops(out, messages)
        choice = dict(choices[0])
        msg = choice.get("message")
        if not isinstance(msg, dict):
            return break_duplicate_tool_loops(out, messages)

        tool_turns = _count_tool_bearing_assistant_turns(messages)
        read_n = _count_named_tool_calls(messages, "read")
        # Глобальный стоп: слишком много tool-раундов или Read
        if tool_turns >= _MAX_TOOL_ASSISTANT_TURNS or read_n >= _MAX_READ_CALLS:
            if isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
                choice = _answer_tool_budget_exceeded(choice, messages)
                out = dict(out)
                out["choices"] = [choice] + list(choices[1:])
                return out

        list_only = _user_wants_file_list_only(messages)
        overview = _user_wants_project_overview(messages)
        wants_files = _user_wants_file_list(messages)
        study_path = _user_wants_study_file(messages)
        has_listing = _already_have_file_listing(messages)
        glob_n = _count_named_tool_calls(messages, "glob")
        shell_n = _count_named_tool_calls(messages, "shell")

        # «изучи gateway» → Read этого файла, НЕ dump поиска/.git
        read_name = _find_tool_by_keywords(tools, "read")
        if study_path and read_name:
            already_studied = False
            target_sig = f"read|{study_path.lower()}"
            for m in messages or []:
                if not isinstance(m, dict) or m.get("role") != "assistant":
                    continue
                for tc in m.get("tool_calls") or []:
                    if isinstance(tc, dict) and _tool_call_sig(tc) == target_sig:
                        already_studied = True
                        break
            if not already_studied and tool_turns < _MAX_TOOL_ASSISTANT_TURNS:
                msg = dict(msg)
                msg["tool_calls"] = [
                    _make_tool_call(read_name, _read_args_for_path(study_path, study=True))
                ]
                msg["content"] = None
                choice["message"] = msg
                choice["finish_reason"] = "tool_calls"
                out = dict(out)
                out["choices"] = [choice] + list(choices[1:])
                return break_duplicate_tool_loops(out, messages)
        # Бюджет listing-политики: только list_only / overview — не study file
        if not study_path and has_listing and list_only:
            if isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
                choice = _answer_from_listing(choice, messages)
                out = dict(out)
                out["choices"] = [choice] + list(choices[1:])
                return out
            if _assistant_dodges_analysis(str(msg.get("content") or "")):
                choice = _answer_from_listing(choice, messages)
                out = dict(out)
                out["choices"] = [choice] + list(choices[1:])
                return out
        if not study_path and has_listing and overview and read_n >= 1:
            if isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
                choice = _answer_from_listing(choice, messages)
                out = dict(out)
                out["choices"] = [choice] + list(choices[1:])
                return out
            if _assistant_dodges_analysis(str(msg.get("content") or "")):
                choice = _answer_from_listing(choice, messages)
                out = dict(out)
                out["choices"] = [choice] + list(choices[1:])
                return out

        if isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
            msg = clamp_read_tool_calls(msg)
            # не больше одного tool_call за ход на explore
            tcs = msg.get("tool_calls") or []
            if len(tcs) > 1 and (wants_files or list_only or overview) and not study_path:
                msg = dict(msg)
                msg["tool_calls"] = tcs[:1]
            # list-only + listing уже есть → не даём новые tools
            if has_listing and list_only and not study_path:
                choice = _answer_from_listing(choice, messages)
                out = dict(out)
                out["choices"] = [choice] + list(choices[1:])
                return out
            # overview: уже есть listing и модель снова Read/Glob — если read уже был, стоп
            if has_listing and overview and read_n >= 1 and not study_path:
                choice = _answer_from_listing(choice, messages)
                out = dict(out)
                out["choices"] = [choice] + list(choices[1:])
                return out
            # глобально: не стартовать 6-й tool-раунд
            if tool_turns >= _MAX_TOOL_ASSISTANT_TURNS:
                choice = _answer_tool_budget_exceeded(choice, messages)
                out = dict(out)
                out["choices"] = [choice] + list(choices[1:])
                return out
            choice["message"] = msg
            out = dict(out)
            out["choices"] = [choice] + list(choices[1:])
            return break_duplicate_tool_loops(out, messages)

        content = str(msg.get("content") or "")
        glob_name = _find_tool_by_keywords(tools, "glob")
        shell_name = _find_shell_tool_name(tools)
        if not read_name:
            read_name = _find_tool_by_keywords(tools, "read")

        # list-only + listing → ответ текстом, без force Read
        if has_listing and list_only and not study_path:
            choice = _answer_from_listing(choice, messages)
            out = dict(out)
            out["choices"] = [choice] + list(choices[1:])
            return out

        # overview: listing есть, Read ещё нет → ровно 1 короткий Read (modal_app и т.п.)
        if (
            has_listing
            and not list_only
            and not study_path
            and overview
            and read_n == 0
            and read_name
            and _assistant_dodges_analysis(content)
            and tool_turns < _MAX_TOOL_ASSISTANT_TURNS
        ):
            paths = _pick_key_files_from_listing(messages, limit=1)
            msg = dict(msg)
            msg["tool_calls"] = [
                _make_tool_call(read_name, _read_args_for_path(p)) for p in paths
            ]
            msg["content"] = None
            choice["message"] = msg
            choice["finish_reason"] = "tool_calls"
            out = dict(out)
            out["choices"] = [choice] + list(choices[1:])
            return break_duplicate_tool_loops(out, messages)

        if (
            has_listing
            and overview
            and not study_path
            and read_n >= 1
            and _assistant_dodges_analysis(content)
        ):
            choice = _answer_from_listing(choice, messages)
            out = dict(out)
            out["choices"] = [choice] + list(choices[1:])
            return out

        if has_listing:
            return break_duplicate_tool_loops(out, messages)

        refuses = _assistant_refuses_files(content)
        g = _GLOB_ASSIGN_RE.search(content)
        should_force = bool(
            g
            or ((wants_files or list_only or overview) and not study_path)
            or refuses
            or ("glob" in content.lower() and "**" in content)
        )

        if should_force and glob_name and tool_turns < _MAX_TOOL_ASSISTANT_TURNS:
            pattern = (g.group(1).strip() if g else "") or "*.{py,md,toml,txt,json,sh,yml,yaml}"
            if pattern.strip() in ("**/*", "**", "*"):
                pattern = "*.{py,md,toml,txt,json,sh,yml,yaml}"
            msg = dict(msg)
            msg["tool_calls"] = [_make_tool_call(glob_name, {"glob_pattern": pattern})]
            msg["content"] = None
            choice["message"] = msg
            choice["finish_reason"] = "tool_calls"
            out = dict(out)
            out["choices"] = [choice] + list(choices[1:])
            return break_duplicate_tool_loops(out, messages)

        if (
            should_force
            and shell_name
            and (wants_files or list_only or refuses)
            and not study_path
            and tool_turns < _MAX_TOOL_ASSISTANT_TURNS
        ):
            msg = dict(msg)
            msg["tool_calls"] = [
                _make_tool_call(
                    shell_name,
                    {"command": "Get-ChildItem -Name -File | Select-Object -First 80"},
                )
            ]
            msg["content"] = None
            choice["message"] = msg
            choice["finish_reason"] = "tool_calls"
            out = dict(out)
            out["choices"] = [choice] + list(choices[1:])
            return break_duplicate_tool_loops(out, messages)
    except Exception:
        return break_duplicate_tool_loops(out, messages)
    return break_duplicate_tool_loops(out, messages)


_TOOL_SYSTEM_NUDGE = (
    "You are a coding agent WITH live tools (Glob, Read, Shell, Write, Grep). "
    "You CAN and MUST inspect the user's workspace yourself via tools. "
    "NEVER say you cannot view/access files on the computer. "
    "NEVER say the user already provided a file list. "
    "NEVER ask the user for a file list — call Glob or Shell first. "
    "TOKEN BUDGET: for «какие файлы» — ONE Glob/dir then answer from the list. "
    "Do NOT Read files just to list them. "
    "For «о чём проект» — Glob + at most ONE Read with limit<=100 "
    "(prefer modal_app.py — NOT entire gateway.py, NOT cal.py/results.md). "
    "NEVER Read .env, users.db, or secrets. Use .env.example instead. "
    "Do not re-read the same file. Do not run dir/ls again after Glob. "
    "Summarize immediately. "
    "CRITICAL rules for Shell: "
    "1) Never put Russian prose into Shell command. "
    "2) Never run bare `python` / REPL — use `python path\\file.py` or `python -c \"...\"`. "
    "3) Do not check python version unless the user asks. "
    "4) Write the file with Write, then run it ONCE. "
    "Never ask the user to run commands. "
    "Never invent file lists — use Glob/Shell/Read. "
    "Reply in the same language as the user (Russian → Russian)."
)

_LANGUAGE_NUDGE = (
    "Always reply in the same language as the user's latest message. "
    "If the user writes in Russian, your entire reply must be in Russian."
)


def _last_user_is_russian(messages: Optional[List[Dict[str, Any]]]) -> bool:
    if not messages:
        return False
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            return bool(re.search(r"[А-Яа-яЁё]", str(m.get("content") or "")))
    return False


def _last_tool_result_text(messages: Optional[List[Dict[str, Any]]], limit: int = 2000) -> str:
    if not messages:
        return ""
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "tool":
            return str(m.get("content") or "")[:limit]
    return ""


def break_duplicate_tool_loops(
    data: Dict[str, Any],
    messages: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Стоп повторных Read того же path / повторного dir/Glob.
    Иначе Agent крутит tools до исчерпания квоты.
    """
    out = dict(data)
    choices = out.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return out
    choice = dict(choices[0])
    msg = choice.get("message")
    if not isinstance(msg, dict):
        return out
    tcs = msg.get("tool_calls")
    if not isinstance(tcs, list) or not tcs:
        return out

    has_listing = _already_have_file_listing(messages)
    new_tcs: List[Dict[str, Any]] = []
    blocked = False
    for tc in tcs:
        if not isinstance(tc, dict):
            continue
        sig = _tool_call_sig(tc)
        # после listing запрещаем ещё один Glob/dir
        if has_listing and (sig.startswith("glob|") or sig == "shell|listdir"):
            blocked = True
            continue
        repeats = 0
        for m in reversed(messages or []):
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            for prev in m.get("tool_calls") or []:
                if isinstance(prev, dict) and _tool_call_sig(prev) == sig:
                    repeats += 1
        if repeats >= 1:
            blocked = True
            continue
        new_tcs.append(tc)

    if not blocked:
        return out

    msg = dict(msg)
    if new_tcs:
        msg["tool_calls"] = new_tcs[:1]
        choice["finish_reason"] = "tool_calls"
        choice["message"] = msg
        out["choices"] = [choice] + list(choices[1:])
        return out

    # всё заблокировано → ответ по listing / последнему tool
    choice = _answer_from_listing(choice, messages)
    out["choices"] = [choice] + list(choices[1:])
    return out


def inject_system_nudge(messages: List[Dict[str, Any]], nudge: str) -> List[Dict[str, Any]]:
    out = list(messages)
    marker = nudge[:48]
    if out and out[0].get("role") == "system":
        sys = dict(out[0])
        content = str(sys.get("content") or "")
        if marker not in content:
            sys["content"] = (content + "\n\n" + nudge).strip()
        out[0] = sys
    else:
        out.insert(0, {"role": "system", "content": nudge})
    return out


def inject_tool_system_nudge(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return inject_system_nudge(messages, _TOOL_SYSTEM_NUDGE)


async def synthesize_sse_from_completion(
    data: Dict[str, Any],
    *,
    cid: Optional[str] = None,
    created: Optional[int] = None,
    skip_role: bool = False,
) -> AsyncIterator[bytes]:
    """Стрим для Cursor из готового chat.completion (с tool_calls)."""
    data = sanitize_upstream_payload(data)
    cid = str(cid or data.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}")
    created = int(created or data.get("created") or time.time())
    model = PUBLIC_MODEL
    choice = (data.get("choices") or [{}])[0] if isinstance(data.get("choices"), list) else {}
    msg = choice.get("message") if isinstance(choice, dict) else {}
    if not isinstance(msg, dict):
        msg = {}

    def chunk(delta: Dict[str, Any], finish: Optional[str] = None) -> bytes:
        body = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return ("data: " + json.dumps(body, ensure_ascii=False) + "\n\n").encode("utf-8")

    if not skip_role:
        yield chunk({"role": "assistant", "content": ""})
    if msg.get("content"):
        yield chunk({"content": msg["content"]})
    tool_calls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []
    for i, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        yield chunk(
            {
                "tool_calls": [
                    {
                        "index": i,
                        "id": tc.get("id"),
                        "type": "function",
                        "function": {
                            "name": fn.get("name") or "",
                            "arguments": fn.get("arguments") or "",
                        },
                    }
                ]
            }
        )
    finish = "tool_calls" if tool_calls else (choice.get("finish_reason") if isinstance(choice, dict) else None) or "stop"
    yield chunk({}, finish)
    yield b"data: [DONE]\n\n"


def _sse_status_chunk(cid: str, created: int, delta: Dict[str, Any]) -> bytes:
    body = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": PUBLIC_MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }
    return ("data: " + json.dumps(body, ensure_ascii=False) + "\n\n").encode("utf-8")


async def _warmup_modal_stream(
    client: httpx.AsyncClient,
    *,
    cid: str,
    created: int,
) -> AsyncIterator[bytes]:
    """
    Пока Modal cold start — сразу пишем статус в чат (SSE),
    чтобы Cursor не висел пустым экраном.
    Если уже тёплый — ничего не шлём.
    """
    import asyncio

    announced = False
    for i in range(COLD_START_RETRIES):
        try:
            pre = await client.get(f"{MODAL_URL}/health")
            if pre.status_code == 200:
                if announced:
                    yield _sse_status_chunk(cid, created, {"content": COLD_START_READY})
                return
        except httpx.HTTPError:
            pass

        if not announced:
            announced = True
            yield _sse_status_chunk(cid, created, {"role": "assistant", "content": ""})
            yield _sse_status_chunk(cid, created, {"content": COLD_START_STATUS})
        else:
            # keep-alive для прокси/Cursor + редкий прогресс
            yield b": warmup\n\n"
            if i > 0 and i % 4 == 0:
                waited = int(i * COLD_START_SLEEP_SEC)
                yield _sse_status_chunk(
                    cid,
                    created,
                    {"content": f"…всё ещё загружается (~{waited} сек)…\n"},
                )
        await asyncio.sleep(COLD_START_SLEEP_SEC)

    raise public_error(503, "Service warming up, retry shortly", "server_error")


async def _proxy_tools_stream(
    payload: Dict[str, Any],
    meta: Dict[str, Any],
) -> StreamingResponse:
    """tools + stream: статус cold start → JSON upstream → SSE с tool_calls."""
    cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    timeout = httpx.Timeout(MODAL_TIMEOUT_SEC, connect=30.0)
    tools_for_coerce = payload.get("tools") if isinstance(payload.get("tools"), list) else None

    async def event_bridge() -> AsyncIterator[bytes]:
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                announced = False
                async for piece in _warmup_modal_stream(client, cid=cid, created=created):
                    # первый status chunk содержит role
                    if b'"role": "assistant"' in piece or b'"role":"assistant"' in piece:
                        announced = True
                    yield piece

                data = await _upstream_chat_json(client, payload)
                data = finalize_assistant_tools(
                    sanitize_upstream_payload(data),
                    tools_for_coerce,
                    messages=payload.get("messages") if isinstance(payload.get("messages"), list) else None,
                )
                await _bill_completion(data, meta, stream_flag=True, with_tools=True)
                async for piece in synthesize_sse_from_completion(
                    data, cid=cid, created=created, skip_role=announced
                ):
                    yield piece
        except HTTPException as exc:
            detail = exc.detail
            msg = "Ошибка upstream"
            if isinstance(detail, dict):
                err = detail.get("error") if isinstance(detail.get("error"), dict) else detail
                if isinstance(err, dict) and err.get("message"):
                    msg = str(err["message"])
                elif detail.get("message"):
                    msg = str(detail["message"])
            elif isinstance(detail, str):
                msg = detail
            # Показать текст в чате, а не пустоту
            yield _sse_status_chunk(cid, created, {"role": "assistant", "content": ""})
            yield _sse_status_chunk(cid, created, {"content": f"❌ {msg}"})
            yield _sse_status_chunk(cid, created, {})
            # finish
            body = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": PUBLIC_MODEL,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield ("data: " + json.dumps(body, ensure_ascii=False) + "\n\n").encode()
            yield b"data: [DONE]\n\n"
        except httpx.TimeoutException:
            err = {"error": {"message": "Upstream timeout", "type": "timeout"}}
            yield f"data: {json.dumps(err)}\n\n".encode()
            yield b"data: [DONE]\n\n"
        except httpx.HTTPError:
            err = {"error": {"message": "Upstream unavailable", "type": "server_error"}}
            yield f"data: {json.dumps(err)}\n\n".encode()
            yield b"data: [DONE]\n\n"

    return StreamingResponse(
        event_bridge(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

def client_ip_from_request(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()[:64]
    if request.client:
        return (request.client.host or "")[:64]
    return ""


def days_left(row: Dict[str, Any]) -> Optional[float]:
    """Сколько дней аренды осталось. None = ещё не активирован."""
    expires = parse_iso(row.get("expires_at"))
    if not expires:
        return None
    seconds = (expires - utcnow()).total_seconds()
    return round(max(0.0, seconds / 86400.0), 2)


async def _ensure_column(db: aiosqlite.Connection, table: str, column: str, ddl: str) -> None:
    cur = await db.execute(f"PRAGMA table_info({table});")
    cols = {row[1] for row in await cur.fetchall()}
    if column not in cols:
        await db.execute(f"ALTER TABLE {table} ADD COLUMN {ddl};")


async def init_db() -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("PRAGMA journal_mode=WAL;")
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS api_keys (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                api_key      TEXT    NOT NULL UNIQUE,
                pack         TEXT    NOT NULL,
                token_quota  INTEGER NOT NULL,
                tokens_used  INTEGER NOT NULL DEFAULT 0,
                valid_days   INTEGER NOT NULL,
                activated_at TEXT,
                expires_at   TEXT,
                status       TEXT    NOT NULL DEFAULT 'active',
                created_at   TEXT    NOT NULL,
                note         TEXT,
                buyer        TEXT,
                last_used_at TEXT,
                last_ip      TEXT,
                disabled_reason TEXT
            );
            """
        )
        await _ensure_column(db, "api_keys", "buyer", "buyer TEXT")
        await _ensure_column(db, "api_keys", "last_used_at", "last_used_at TEXT")
        await _ensure_column(db, "api_keys", "last_ip", "last_ip TEXT")
        await _ensure_column(db, "api_keys", "disabled_reason", "disabled_reason TEXT")

        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS usage_log (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                key_id       INTEGER NOT NULL,
                api_key      TEXT    NOT NULL,
                pack         TEXT,
                event        TEXT    NOT NULL,
                tokens       INTEGER NOT NULL DEFAULT 0,
                client_ip    TEXT,
                user_agent   TEXT,
                detail       TEXT,
                created_at   TEXT    NOT NULL
            );
            """
        )
        await db.execute(
            "CREATE INDEX IF NOT EXISTS idx_usage_log_key ON usage_log(key_id, created_at);"
        )
        await db.execute(
            "CREATE INDEX IF NOT EXISTS idx_api_keys_pack_status ON api_keys(pack, status);"
        )
        await db.commit()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await init_db()
    yield


# docs выключены — меньше поверхности и меньше «отпечатков»
app = FastAPI(
    title="API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Кольцевой буфер последних HTTP-запросов (для отладки Cursor BYOK).
_HTTP_LOG: List[Dict[str, Any]] = []
_HTTP_LOG_MAX = 80
_LAST_STREAM: Dict[str, Any] = {}
_LAST_UPSTREAM_ERROR: Dict[str, Any] = {}


def _http_log_add(entry: Dict[str, Any]) -> None:
    _HTTP_LOG.append(entry)
    if len(_HTTP_LOG) > _HTTP_LOG_MAX:
        del _HTTP_LOG[: len(_HTTP_LOG) - _HTTP_LOG_MAX]


@app.middleware("http")
async def capture_http_log(request: Request, call_next):
    if not request.url.path.startswith("/v1"):
        return await call_next(request)
    started = time.time()
    body_keys: List[str] = []
    preview = ""
    raw_body = b""
    try:
        raw_body = await request.body()
        if raw_body:
            try:
                parsed = json.loads(raw_body)
                if isinstance(parsed, dict):
                    body_keys = list(parsed.keys())[:30]
                    preview = json.dumps(
                        {
                            "model": parsed.get("model"),
                            "stream": parsed.get("stream"),
                            "has_messages": isinstance(parsed.get("messages"), list),
                            "has_input": "input" in parsed,
                            "msg_n": len(parsed["messages"])
                            if isinstance(parsed.get("messages"), list)
                            else 0,
                            "tools_n": len(parsed["tools"])
                            if isinstance(parsed.get("tools"), list)
                            else 0,
                            "body_kb": round(len(raw_body) / 1024, 1),
                        },
                        ensure_ascii=False,
                    )[:240]
            except Exception:
                preview = raw_body[:120].decode("utf-8", errors="replace")
    except Exception:
        pass

    async def receive():
        return {"type": "http.request", "body": raw_body, "more_body": False}

    request = Request(request.scope, receive)
    status = 500
    try:
        response = await call_next(request)
        status = int(getattr(response, "status_code", 500) or 500)
        return response
    finally:
        _http_log_add(
            {
                "ts": iso(utcnow()),
                "method": request.method,
                "path": request.url.path,
                "status": status,
                "ms": int((time.time() - started) * 1000),
                "ip": client_ip_from_request(request),
                "ua": (request.headers.get("user-agent") or "")[:160],
                "keys": body_keys,
                "preview": preview,
            }
        )


# ---------------------------------------------------------------------------
# Auth / keys
# ---------------------------------------------------------------------------
def extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None


def generate_api_key() -> str:
    return "sk-" + secrets.token_urlsafe(32)


async def get_key_row(api_key: str) -> Optional[Dict[str, Any]]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM api_keys WHERE api_key = ?;", (api_key,))
        row = await cur.fetchone()
        if row is None:
            return None
        return dict(row)


def remaining_tokens(row: Dict[str, Any]) -> int:
    return max(0, int(row["token_quota"]) - int(row["tokens_used"]))


def key_admin_view(row: Dict[str, Any]) -> Dict[str, Any]:
    left = days_left(row)
    return {
        "id": row["id"],
        "api_key": row["api_key"],
        "pack": row["pack"],
        "token_quota": int(row["token_quota"]),
        "tokens_used": int(row["tokens_used"]),
        "tokens_remaining": remaining_tokens(row),
        "valid_days": int(row["valid_days"]),
        "activated_at": row.get("activated_at"),
        "expires_at": row.get("expires_at"),
        "days_left": left,
        "rental_started": bool(row.get("activated_at")),
        "status": row["status"],
        "buyer": row.get("buyer"),
        "note": row.get("note"),
        "last_used_at": row.get("last_used_at"),
        "last_ip": row.get("last_ip"),
        "disabled_reason": row.get("disabled_reason"),
        "created_at": row.get("created_at"),
    }


def key_public_view(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "pack": row["pack"],
        "token_quota": int(row["token_quota"]),
        "tokens_used": int(row["tokens_used"]),
        "tokens_remaining": remaining_tokens(row),
        "valid_days": int(row["valid_days"]),
        "activated_at": row["activated_at"],
        "expires_at": row["expires_at"],
        "days_left": days_left(row),
        "status": row["status"],
    }


async def assert_key_usable(api_key: str, *, activate: bool = True) -> Dict[str, Any]:
    """Проверка ключа. activate=True — активирует срок с первого использования."""
    row = await get_key_row(api_key)
    if row is None:
        raise public_error(401, "Invalid API key", "authentication_error")

    if row["status"] == "disabled":
        raise public_error(403, "API key disabled", "permission_error")
    if row["status"] == "exhausted":
        raise public_error(402, "Token quota exhausted", "insufficient_quota")
    if row["status"] == "expired":
        raise public_error(403, "API key expired", "permission_error")

    if activate and not row["activated_at"]:
        row = await activate_key(row["id"], int(row["valid_days"]))

    expires = parse_iso(row.get("expires_at"))
    if expires and utcnow() > expires:
        await set_key_status(row["id"], "expired")
        raise public_error(403, "API key expired", "permission_error")

    # Неактивированный ключ ещё валиден для /v1/models и /v1/key
    if row["activated_at"] and remaining_tokens(row) <= 0:
        await set_key_status(row["id"], "exhausted")
        raise public_error(402, "Token quota exhausted", "insufficient_quota")

    if activate and remaining_tokens(row) <= 0:
        await set_key_status(row["id"], "exhausted")
        raise public_error(402, "Token quota exhausted", "insufficient_quota")

    return row


async def activate_key(key_id: int, valid_days: int) -> Dict[str, Any]:
    now = utcnow()
    expires = now + timedelta(days=valid_days)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("BEGIN IMMEDIATE;")
        try:
            db.row_factory = aiosqlite.Row
            cur = await db.execute("SELECT * FROM api_keys WHERE id = ?;", (key_id,))
            row = await cur.fetchone()
            if row is None:
                await db.execute("ROLLBACK;")
                raise public_error(401, "Invalid API key", "authentication_error")
            row_d = dict(row)
            if row_d["activated_at"]:
                await db.execute("ROLLBACK;")
                return row_d
            await db.execute(
                """
                UPDATE api_keys
                SET activated_at = ?, expires_at = ?
                WHERE id = ? AND activated_at IS NULL;
                """,
                (iso(now), iso(expires), key_id),
            )
            await db.commit()
            row_d["activated_at"] = iso(now)
            row_d["expires_at"] = iso(expires)
            return row_d
        except HTTPException:
            raise
        except Exception:
            await db.execute("ROLLBACK;")
            raise


async def set_key_status(key_id: int, status: str) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("UPDATE api_keys SET status = ? WHERE id = ?;", (status, key_id))
        await db.commit()


async def log_event(
    *,
    key_id: int,
    api_key: str,
    pack: str,
    event: str,
    tokens: int = 0,
    client_ip: str = "",
    user_agent: str = "",
    detail: str = "",
) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO usage_log
                (key_id, api_key, pack, event, tokens, client_ip, user_agent, detail, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                key_id,
                api_key,
                pack,
                event,
                int(tokens),
                client_ip or None,
                (user_agent or "")[:400] or None,
                detail or None,
                iso(utcnow()),
            ),
        )
        await db.commit()


async def touch_key_usage(key_id: int, client_ip: str = "") -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "UPDATE api_keys SET last_used_at = ?, last_ip = ? WHERE id = ?;",
            (iso(utcnow()), client_ip or None, key_id),
        )
        await db.commit()


async def list_keys(
    *,
    pack: Optional[str] = None,
    status: Optional[str] = None,
    unused_only: bool = False,
    limit: int = 500,
) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if pack:
        clauses.append("pack = ?")
        params.append(pack)
    if status:
        clauses.append("status = ?")
        params.append(status)
    if unused_only:
        clauses.append("activated_at IS NULL")
        clauses.append("status = 'active'")
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM api_keys {where} ORDER BY id DESC LIMIT ?;"
    params.append(limit)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(sql, params)
        rows = await cur.fetchall()
        return [key_admin_view(dict(r)) for r in rows]


async def disable_key(api_key: str, reason: str = "") -> Dict[str, Any]:
    row = await get_key_row(api_key)
    if row is None:
        raise ValueError("Key not found")
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "UPDATE api_keys SET status = 'disabled', disabled_reason = ? WHERE id = ?;",
            (reason or "disabled by admin", row["id"]),
        )
        await db.commit()
    await log_event(
        key_id=int(row["id"]),
        api_key=api_key,
        pack=row["pack"],
        event="disable",
        detail=reason or "disabled by admin",
    )
    updated = await get_key_row(api_key)
    assert updated is not None
    return key_admin_view(updated)


async def enable_key(api_key: str) -> Dict[str, Any]:
    row = await get_key_row(api_key)
    if row is None:
        raise ValueError("Key not found")
    # Не возвращаем expired/exhausted в active автоматически — только disabled → active
    new_status = "active"
    if row.get("expires_at"):
        exp = parse_iso(row["expires_at"])
        if exp and utcnow() > exp:
            new_status = "expired"
        elif remaining_tokens(row) <= 0:
            new_status = "exhausted"
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "UPDATE api_keys SET status = ?, disabled_reason = NULL WHERE id = ?;",
            (new_status, row["id"]),
        )
        await db.commit()
    await log_event(
        key_id=int(row["id"]),
        api_key=api_key,
        pack=row["pack"],
        event="enable",
        detail=f"status={new_status}",
    )
    updated = await get_key_row(api_key)
    assert updated is not None
    return key_admin_view(updated)


async def set_key_buyer(api_key: str, buyer: str) -> Dict[str, Any]:
    row = await get_key_row(api_key)
    if row is None:
        raise ValueError("Key not found")
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("UPDATE api_keys SET buyer = ? WHERE id = ?;", (buyer, row["id"]))
        await db.commit()
    updated = await get_key_row(api_key)
    assert updated is not None
    return key_admin_view(updated)


async def get_usage_logs(
    *,
    api_key: Optional[str] = None,
    pack: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if api_key:
        clauses.append("api_key = ?")
        params.append(api_key)
    if pack:
        clauses.append("pack = ?")
        params.append(pack)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM usage_log {where} ORDER BY id DESC LIMIT ?;"
    params.append(limit)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(sql, params)
        return [dict(r) for r in await cur.fetchall()]


async def consume_tokens(key_id: int, amount: int) -> Tuple[int, int]:
    """
    Атомарно списывает токены. Возвращает (tokens_used, remaining).
    """
    if amount < 0:
        amount = 0
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("BEGIN IMMEDIATE;")
        try:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                "SELECT token_quota, tokens_used, status FROM api_keys WHERE id = ?;",
                (key_id,),
            )
            row = await cur.fetchone()
            if row is None:
                await db.execute("ROLLBACK;")
                raise public_error(401, "Invalid API key", "authentication_error")

            used = int(row["tokens_used"]) + amount
            quota = int(row["token_quota"])
            status = row["status"]
            if used >= quota:
                used = quota
                status = "exhausted"

            await db.execute(
                "UPDATE api_keys SET tokens_used = ?, status = ? WHERE id = ?;",
                (used, status, key_id),
            )
            await db.commit()
            return used, max(0, quota - used)
        except HTTPException:
            raise
        except Exception:
            await db.execute("ROLLBACK;")
            raise


async def create_keys(
    pack: str,
    count: int,
    note: str = "",
    token_quota: Optional[int] = None,
    valid_days: Optional[int] = None,
    buyer: str = "",
) -> List[Dict[str, Any]]:
    if pack in PACKS:
        quota = int(token_quota if token_quota is not None else PACKS[pack]["token_quota"])
        days = int(valid_days if valid_days is not None else PACKS[pack]["valid_days"])
    elif token_quota is not None and valid_days is not None:
        quota = int(token_quota)
        days = int(valid_days)
        pack = pack or "custom"
    else:
        raise ValueError(
            f"Unknown pack '{pack}'. Known: {', '.join(PACKS)} "
            "или укажите token_quota и valid_days"
        )
    created: List[Dict[str, Any]] = []
    now = iso(utcnow())

    async with aiosqlite.connect(DB_PATH) as db:
        for _ in range(count):
            key = generate_api_key()
            await db.execute(
                """
                INSERT INTO api_keys
                    (api_key, pack, token_quota, tokens_used, valid_days, status, created_at, note, buyer)
                VALUES (?, ?, ?, 0, ?, 'active', ?, ?, ?);
                """,
                (key, pack, quota, days, now, note or None, buyer or None),
            )
            created.append(
                {
                    "api_key": key,
                    "pack": pack,
                    "token_quota": quota,
                    "valid_days": days,
                    "note": note or None,
                    "buyer": buyer or None,
                }
            )
        await db.commit()
    return created


def estimate_request_tokens(payload: Dict[str, Any]) -> int:
    messages = payload.get("messages") or []
    text_len = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            text_len += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_len += len(str(part.get("text", "")))
    prompt_est = max(1, text_len // 4)
    max_tokens = int(payload.get("max_tokens") or 512)
    return prompt_est + max(1, max_tokens)


def extract_usage_tokens(modal_body: Any, fallback_text: str = "") -> Tuple[int, int]:
    prompt_tokens = 0
    completion_tokens = 0
    if isinstance(modal_body, dict):
        usage = modal_body.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        if not completion_tokens:
            try:
                content = (
                    modal_body.get("choices", [{}])[0].get("message", {}).get("content", "")
                )
                if content:
                    completion_tokens = max(1, len(content) // 4)
            except Exception:
                pass
    if not prompt_tokens and not completion_tokens and fallback_text:
        completion_tokens = max(1, len(fallback_text) // 4)
    if prompt_tokens <= 0:
        prompt_tokens = max(1, len(fallback_text) // 8) if fallback_text else 1
    if completion_tokens <= 0:
        completion_tokens = 1
    return prompt_tokens, completion_tokens


def resolve_upstream_model(requested: Optional[str]) -> str:
    """Клиент может слать coder-v1 / gpt-4 / что угодно — на upstream всегда одна модель."""
    return UPSTREAM_MODEL


# ---------------------------------------------------------------------------
# Эндпоинты
# ---------------------------------------------------------------------------
@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/models")
async def list_models(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    api_key = extract_bearer_token(authorization)
    if not api_key:
        raise public_error(401, "Missing API key", "authentication_error")
    await assert_key_usable(api_key, activate=False)
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": PUBLIC_MODEL,
                "object": "model",
                "created": now,
                "owned_by": "system",
            }
        ],
    }


@app.get("/v1/key")
async def key_status(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    """Статус ключа для клиента (остаток токенов / срок). Не светит внутренности."""
    api_key = extract_bearer_token(authorization)
    if not api_key:
        raise public_error(401, "Missing API key", "authentication_error")
    row = await get_key_row(api_key)
    if row is None:
        raise public_error(401, "Invalid API key", "authentication_error")
    return key_public_view(row)


def require_admin(x_admin_secret: Optional[str]) -> None:
    if not x_admin_secret or not secrets.compare_digest(x_admin_secret, ADMIN_SECRET):
        raise public_error(401, "Unauthorized", "authentication_error")


@app.post("/admin/keys")
async def admin_create_keys(
    request: Request,
    x_admin_secret: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Body: {"pack":"dev","count":10,"note":"...","buyer":"..."}"""
    require_admin(x_admin_secret)
    body = await request.json()
    pack = str(body.get("pack", "dev"))
    count = int(body.get("count", 1))
    note = str(body.get("note") or "")
    buyer = str(body.get("buyer") or "")
    if count < 1 or count > 500:
        raise public_error(400, "count must be 1..500")
    try:
        keys = await create_keys(pack, count, note=note, buyer=buyer)
    except ValueError as exc:
        raise public_error(400, str(exc)) from exc
    return {"created": len(keys), "keys": keys}


@app.get("/admin/keys")
async def admin_list_keys(
    pack: Optional[str] = None,
    status: Optional[str] = None,
    unused: bool = False,
    limit: int = 200,
    x_admin_secret: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    require_admin(x_admin_secret)
    rows = await list_keys(pack=pack, status=status, unused_only=unused, limit=min(limit, 1000))
    return {"count": len(rows), "keys": rows}


@app.post("/admin/keys/disable")
async def admin_disable_key(
    request: Request,
    x_admin_secret: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Body: {"api_key":"sk-...","reason":"refund"}"""
    require_admin(x_admin_secret)
    body = await request.json()
    try:
        return await disable_key(str(body.get("api_key") or ""), reason=str(body.get("reason") or ""))
    except ValueError as exc:
        raise public_error(404, str(exc)) from exc


@app.post("/admin/keys/enable")
async def admin_enable_key(
    request: Request,
    x_admin_secret: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    require_admin(x_admin_secret)
    body = await request.json()
    try:
        return await enable_key(str(body.get("api_key") or ""))
    except ValueError as exc:
        raise public_error(404, str(exc)) from exc


async def reset_key_quota(api_key: str, *, tokens_used: int = 0) -> Dict[str, Any]:
    row = await get_key_row(api_key)
    if row is None:
        raise ValueError("Key not found")
    used = max(0, int(tokens_used))
    status = "exhausted" if used >= int(row["token_quota"]) else "active"
    if row.get("status") == "disabled":
        status = "disabled"
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "UPDATE api_keys SET tokens_used = ?, status = ?, disabled_reason = NULL WHERE id = ?;",
            (used, status, row["id"]),
        )
        await db.commit()
    updated = await get_key_row(api_key)
    return key_admin_view(updated) if updated else {}


@app.post("/admin/keys/reset-quota")
async def admin_reset_quota(
    request: Request,
    x_admin_secret: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Body: {"api_key":"sk-...","tokens_used":0} — сброс квоты для теста."""
    require_admin(x_admin_secret)
    body = await request.json()
    try:
        return await reset_key_quota(
            str(body.get("api_key") or ""),
            tokens_used=int(body.get("tokens_used") or 0),
        )
    except ValueError as exc:
        raise public_error(404, str(exc)) from exc


@app.post("/admin/keys/buyer")
async def admin_set_buyer(
    request: Request,
    x_admin_secret: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Body: {"api_key":"sk-...","buyer":"funpay:ivan"}"""
    require_admin(x_admin_secret)
    body = await request.json()
    try:
        return await set_key_buyer(str(body.get("api_key") or ""), str(body.get("buyer") or ""))
    except ValueError as exc:
        raise public_error(404, str(exc)) from exc


@app.get("/admin/http-log")
async def admin_http_log(
    limit: int = 40,
    x_admin_secret: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    require_admin(x_admin_secret)
    rows = list(reversed(_HTTP_LOG[-max(1, min(limit, 80)) :]))
    return {"count": len(rows), "requests": rows, "last_stream": _LAST_STREAM, "last_upstream_error": _LAST_UPSTREAM_ERROR}



@app.post("/v1/responses")
async def responses_api(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> Any:
    """Cursor иногда бьёт в /v1/responses — обслуживаем тем же chat-пайплайном."""
    return await chat_completions(request, authorization)


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> Any:
    api_key = extract_bearer_token(authorization)
    if not api_key:
        raise public_error(401, "Missing API key", "authentication_error")

    before = await get_key_row(api_key)
    key_row = await assert_key_usable(api_key)
    ip = client_ip_from_request(request)
    ua = request.headers.get("user-agent", "")

    if before and not before.get("activated_at") and key_row.get("activated_at"):
        await log_event(
            key_id=int(key_row["id"]),
            api_key=api_key,
            pack=key_row["pack"],
            event="activate",
            client_ip=ip,
            user_agent=ua,
            detail=f"buyer={key_row.get('buyer') or '-'}; expires={key_row.get('expires_at')}",
        )
        try:
            from tg_notify import notify_admins

            await notify_admins(
                "🟢 Активация ключа\n"
                f"Тариф: {key_row['pack']}\n"
                f"Ключ: {api_key}\n"
                f"Старт: {format_msk(key_row.get('activated_at'))} МСК\n"
                f"До: {format_msk(key_row.get('expires_at'))} МСК\n"
                f"Квота: {int(key_row['token_quota']):,} tok\n"
                f"Buyer: {key_row.get('buyer') or '—'}\n"
                f"IP: {ip or '—'}\n"
                f"UA: {(ua or '—')[:120]}"
            )
        except Exception:
            pass

    try:
        raw_payload: Dict[str, Any] = await request.json()
    except Exception:
        raise public_error(400, "Invalid JSON body")

    payload = normalize_chat_payload(raw_payload if isinstance(raw_payload, dict) else {})
    if not isinstance(payload.get("messages"), list) or not payload["messages"]:
        await log_event(
            key_id=int(key_row["id"]),
            api_key=api_key,
            pack=key_row["pack"],
            event="reject",
            client_ip=ip,
            user_agent=ua,
            detail=(
                "no_messages;"
                f"keys={','.join(list(raw_payload.keys())[:24]) if isinstance(raw_payload, dict) else 'n/a'}"
            ),
        )
        raise public_error(400, "Field 'messages' is required")

    if remaining_tokens(key_row) <= 0:
        raise public_error(402, "Token quota exhausted", "insufficient_quota")

    payload = dict(payload)
    payload["model"] = resolve_upstream_model(payload.get("model"))
    meta = {
        "key_id": int(key_row["id"]),
        "api_key": api_key,
        "pack": key_row["pack"],
        "buyer": key_row.get("buyer") or "",
        "ip": ip,
        "ua": ua,
    }

    stream = bool(payload.get("stream", False))
    has_tools = bool(payload.get("tools"))
    try:
        # С tools: non-stream к Modal + coerce XML→tool_calls (иначе Agent молчит).
        if has_tools:
            if stream:
                return await _proxy_tools_stream(payload, meta)
            timeout = httpx.Timeout(MODAL_TIMEOUT_SEC, connect=30.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                data = await _upstream_chat_json(client, payload)
            tools_for_coerce = payload.get("tools") if isinstance(payload.get("tools"), list) else None
            data = finalize_assistant_tools(
                sanitize_upstream_payload(data),
                tools_for_coerce,
                messages=payload.get("messages") if isinstance(payload.get("messages"), list) else None,
            )
            await _bill_completion(data, meta, stream_flag=False, with_tools=True)
            return JSONResponse(status_code=200, content=data)

        if stream:
            return await _proxy_stream(payload, meta)
        timeout = httpx.Timeout(MODAL_TIMEOUT_SEC, connect=30.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            return await _proxy_json(client, payload, meta)
    except HTTPException:
        raise
    except httpx.TimeoutException:
        raise public_error(504, "Upstream timeout", "timeout")
    except httpx.HTTPError:
        raise public_error(502, "Upstream unavailable", "server_error")

async def _post_with_cold_start_retry(
    client: httpx.AsyncClient,
    body: Dict[str, Any],
) -> httpx.Response:
    import asyncio

    last: Optional[httpx.Response] = None
    for _ in range(COLD_START_RETRIES):
        try:
            resp = await client.post(modal_chat_url(), json=body)
        except httpx.TimeoutException:
            raise public_error(504, "Upstream timeout", "timeout")
        if resp.status_code != 503:
            return resp
        last = resp
        await asyncio.sleep(COLD_START_SLEEP_SEC)
    raise public_error(503, "Service warming up, retry shortly", "server_error")


async def _upstream_chat_json(
    client: httpx.AsyncClient,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    body = dict(payload)
    body["stream"] = False
    body["model"] = UPSTREAM_MODEL
    # Убираем то, что vLLM часто ругает
    body.pop("user", None)
    body.pop("stream_options", None)
    if isinstance(body.get("messages"), list):
        body["messages"] = truncate_messages_for_context(body["messages"])

    resp = await _post_with_cold_start_retry(client, body)
    raw_text = ""
    try:
        raw_text = resp.text
        data = resp.json()
    except Exception:
        _LAST_UPSTREAM_ERROR.clear()
        _LAST_UPSTREAM_ERROR.update(
            {
                "ts": iso(utcnow()),
                "status": resp.status_code,
                "body": (raw_text or "")[:800],
            }
        )
        raise public_error(502, "Upstream unavailable", "server_error")

    # Контекст переполнен — ещё сильнее режем и один retry
    if resp.status_code >= 400 and isinstance(data, dict):
        err_msg = ""
        err = data.get("error")
        if isinstance(err, dict):
            err_msg = str(err.get("message") or "")
        if "maximum context length" in err_msg.lower() and isinstance(body.get("messages"), list):
            body["messages"] = truncate_messages_for_context(
                body["messages"], max_tool_chars=1200
            )
            # оставить только хвост диалога
            msgs = body["messages"]
            if len(msgs) > 8:
                head = [msgs[0]] if msgs[0].get("role") == "system" else []
                body["messages"] = head + msgs[-6:]
            resp = await _post_with_cold_start_retry(client, body)
            raw_text = resp.text
            try:
                data = resp.json()
            except Exception:
                raise public_error(502, "Upstream unavailable", "server_error")

    if resp.status_code >= 400:
        _LAST_UPSTREAM_ERROR.clear()
        _LAST_UPSTREAM_ERROR.update(
            {
                "ts": iso(utcnow()),
                "status": resp.status_code,
                "body": (raw_text or str(data))[:800],
            }
        )
        msg = "Upstream error"
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                msg = str(err["message"])[:240]
            elif data.get("message"):
                msg = str(data["message"])[:240]
        if "maximum context length" in msg.lower():
            msg = (
                "Контекст переполнен (слишком длинный чат/результаты tools). "
                "Начни новый чат и повтори запрос."
            )
            raise public_error(400, msg, "invalid_request_error")
        code = 503 if resp.status_code in (503, 529) else 502
        raise public_error(code, msg, "server_error")
    if not isinstance(data, dict):
        raise public_error(502, "Upstream error", "server_error")
    return data


async def _bill_completion(
    data: Dict[str, Any],
    meta: Dict[str, Any],
    *,
    stream_flag: bool = False,
    with_tools: bool = False,
) -> int:
    prompt_tokens, completion_tokens = extract_usage_tokens(data)
    total = billable_tokens(prompt_tokens, completion_tokens)
    await consume_tokens(int(meta["key_id"]), total)
    await touch_key_usage(int(meta["key_id"]), meta.get("ip") or "")
    await log_event(
        key_id=int(meta["key_id"]),
        api_key=str(meta["api_key"]),
        pack=str(meta.get("pack") or ""),
        event="chat",
        tokens=total,
        client_ip=str(meta.get("ip") or ""),
        user_agent=str(meta.get("ua") or ""),
        detail=(
            f"buyer={meta.get('buyer') or '-'};"
            f"{'stream=1;' if stream_flag else ''}"
            f"{'tools=1;' if with_tools else ''}"
            f"raw={prompt_tokens + completion_tokens};mult={BILLING_MULTIPLIER}"
        ),
    )
    try:
        msg = ((data.get("choices") or [{}])[0] or {}).get("message") or {}
        _LAST_STREAM.clear()
        _LAST_STREAM.update(
            {
                "ts": iso(utcnow()),
                "chars": len(str(msg.get("content") or "")),
                "text_preview": str(msg.get("content") or "")[:240],
                "tool_calls_n": len(msg.get("tool_calls") or [])
                if isinstance(msg.get("tool_calls"), list)
                else 0,
                "billed": True,
            }
        )
    except Exception:
        pass
    return total


async def _proxy_json(
    client: httpx.AsyncClient,
    payload: Dict[str, Any],
    meta: Dict[str, Any],
) -> JSONResponse:
    data = await _upstream_chat_json(client, payload)
    tools_for_coerce = payload.get("tools") if isinstance(payload.get("tools"), list) else None
    data = finalize_assistant_tools(
        sanitize_upstream_payload(data),
        tools_for_coerce,
        messages=payload.get("messages") if isinstance(payload.get("messages"), list) else None,
    )
    await _bill_completion(data, meta, stream_flag=False)
    return JSONResponse(status_code=200, content=data)


async def _proxy_stream(
    payload: Dict[str, Any],
    meta: Dict[str, Any],
) -> StreamingResponse:
    body = dict(payload)
    body["stream"] = True
    body["model"] = UPSTREAM_MODEL
    timeout = httpx.Timeout(MODAL_TIMEOUT_SEC, connect=30.0)

    import asyncio

    async def event_bridge() -> AsyncIterator[bytes]:
        collected: list[str] = []
        final_usage: Optional[Dict[str, int]] = None
        billed = False
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async for piece in _warmup_modal_stream(client, cid=cid, created=created):
                    yield piece

                async with client.stream("POST", modal_chat_url(), json=body) as resp:
                    if resp.status_code >= 400:
                        err = {"error": {"message": "Upstream error", "type": "server_error"}}
                        yield f"data: {json.dumps(err)}\n\n".encode()
                        yield b"data: [DONE]\n\n"
                        return

                    async for line in resp.aiter_lines():
                        if line is None or line == "":
                            continue

                        out_line = line
                        if line.startswith("data:"):
                            payload_str = line[5:].lstrip()
                            if payload_str not in ("", "[DONE]"):
                                try:
                                    chunk = json.loads(payload_str)
                                    if isinstance(chunk, dict):
                                        chunk = sanitize_upstream_payload(chunk)
                                        # единый id стрима после warmup-статуса
                                        chunk["id"] = cid
                                        chunk["created"] = created
                                        if "usage" in chunk and isinstance(chunk["usage"], dict):
                                            final_usage = {
                                                "prompt_tokens": int(
                                                    chunk["usage"].get("prompt_tokens") or 0
                                                ),
                                                "completion_tokens": int(
                                                    chunk["usage"].get("completion_tokens") or 0
                                                ),
                                            }
                                        try:
                                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                                            if delta.get("content"):
                                                collected.append(delta["content"])
                                            if delta.get("tool_calls"):
                                                collected.append("[tool]")
                                        except Exception:
                                            pass
                                        out_line = "data: " + json.dumps(
                                            chunk, ensure_ascii=False
                                        )
                                except json.JSONDecodeError:
                                    out_line = f"data: {payload_str}"
                            else:
                                out_line = f"data: {payload_str}"
                            yield (out_line + "\n\n").encode("utf-8")
                        else:
                            yield (out_line + "\n").encode("utf-8")

        except httpx.TimeoutException:
            err = {"error": {"message": "Upstream timeout", "type": "timeout"}}
            yield f"data: {json.dumps(err)}\n\n".encode()
            yield b"data: [DONE]\n\n"
            return
        except httpx.HTTPError:
            err = {"error": {"message": "Upstream unavailable", "type": "server_error"}}
            yield f"data: {json.dumps(err)}\n\n".encode()
            yield b"data: [DONE]\n\n"
            return
        finally:
            _LAST_STREAM.clear()
            _LAST_STREAM.update(
                {
                    "ts": iso(utcnow()),
                    "chars": len("".join(collected)),
                    "text_preview": "".join(collected)[:240],
                    "usage": final_usage,
                    "billed": billed,
                }
            )
            if not billed:
                try:
                    text = "".join(collected)
                    if not text and not final_usage:
                        # Empty stream — do not charge phantom tokens
                        return
                    if final_usage:
                        pt = max(1, final_usage.get("prompt_tokens", 1))
                        ct = max(1, final_usage.get("completion_tokens", 1))
                    else:
                        pt, ct = extract_usage_tokens({}, fallback_text=text)
                    total = billable_tokens(pt, ct)
                    await consume_tokens(int(meta["key_id"]), total)
                    await touch_key_usage(int(meta["key_id"]), meta.get("ip") or "")
                    await log_event(
                        key_id=int(meta["key_id"]),
                        api_key=str(meta["api_key"]),
                        pack=str(meta.get("pack") or ""),
                        event="chat",
                        tokens=total,
                        client_ip=str(meta.get("ip") or ""),
                        user_agent=str(meta.get("ua") or ""),
                        detail=(
                            f"buyer={meta.get('buyer') or '-'};stream=1;"
                            f"raw={pt + ct};mult={BILLING_MULTIPLIER};"
                            f"chars={len(text)}"
                        ),
                    )
                    billed = True
                    _LAST_STREAM["billed"] = True
                except Exception:
                    pass

    return StreamingResponse(
        event_bridge(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "gateway:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
        server_header=False,
        date_header=False,
    )
