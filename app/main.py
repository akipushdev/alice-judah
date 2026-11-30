"""alice-judah FastAPI OpenAI-compatible voice bridge for Yandex Station."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shlex
import time
import uuid
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("alice-judah")

VOICE_API_TOKEN = os.getenv("VOICE_API_TOKEN", "").strip()
AGY_EXEC_MODE = os.getenv("AGY_EXEC_MODE", "ssh").strip().lower()
HOST_SSH_TARGET = os.getenv("HOST_SSH_TARGET", "alex@172.17.0.1").strip()
HOST_SSH_KEY = os.getenv("HOST_SSH_KEY", "/app/keys/vps_host_key").strip()
AGY_PATH = os.getenv("AGY_PATH", "/home/alex/.local/bin/agy").strip()
WORKSPACE_DIR = os.getenv("WORKSPACE_DIR", "/home/alex/ai/engram").strip()
VOICE_CONVERSATION_ID = os.getenv("VOICE_CONVERSATION_ID", "").strip()
AGY_TIMEOUT_SECONDS = int(os.getenv("AGY_TIMEOUT_SECONDS", "180"))

TG_MIRROR_ENABLED = os.getenv("TG_MIRROR_ENABLED", "true").strip().lower() in ("1", "true", "yes")
TG_BOT_TOKEN = os.getenv("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.getenv("TG_CHAT_ID", "").strip()

MODEL_ID = "judah-alice"

VOICE_SYSTEM_PROMPT = """[SOURCE: YANDEX_ALICE_SPEAKER | MODE: VOICE_TTS]
Ты отвечаешь Александру через умную колонку Яндекс Станция (Алиса).
Твой текстовый ответ сразу будет озвучен вслух синтезом речи Алисы.

Правила ответа:
1. Отвечай коротко и по делу (1 - 3 предложения, максимум ~300 - 400 символов), живым разговорным языком от мужского лица (персона Джуда).
2. СТРОГО ЗАПРЕЩЕНО в ответе: Markdown (звёздочки, решётки, бэктики), таблицы, списки с буллитами, URL, пути к файлам (file://...), длинные скобки и технические коды. Пиши числа и время так, чтобы их удобно было читать вслух.
3. Если Александр просит что-то запомнить, записать в поток (05_flow/), обновить контекст, поставить задачу или занести событие - выполняй это в engram и синхронизируй с Git (git pull --rebase, commit, push) точно так же, как при работе с Mac или из Telegram, а вслух коротко подтверди результат.
4. Не переспрашивай лишнего, если действие однозначно."""

app = FastAPI(title="alice-judah", version="0.1.0")
security = HTTPBearer(auto_error=False)
agy_lock = asyncio.Lock()


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[ChatMessage]
    stream: bool = False


def verify_token(credentials: HTTPAuthorizationCredentials | None = Depends(security)) -> None:
    if not VOICE_API_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="VOICE_API_TOKEN is not configured",
        )
    if credentials is None or credentials.credentials != VOICE_API_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing Bearer token",
        )


def extract_user_text(messages: list[ChatMessage]) -> str:
    """Extract the latest user message text (supporting string or OpenAI content parts)."""
    for msg in reversed(messages):
        if msg.role == "user":
            if isinstance(msg.content, str):
                return msg.content.strip()
            if isinstance(msg.content, list):
                parts = [p.get("text", "") for p in msg.content if isinstance(p, dict) and p.get("type") == "text"]
                return " ".join(parts).strip()
    return ""


def clean_for_tts(text: str) -> str:
    """Strip Markdown, file links, and URLs so Alice TTS reads text naturally."""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[`*_#>~]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def build_agy_command(prompt: str) -> tuple[list[str], str | None]:
    """Build subprocess argv and optional cwd depending on AGY_EXEC_MODE."""
    agy_args = [
        AGY_PATH,
        "--dangerously-skip-permissions",
        "--print-timeout",
        f"{max(AGY_TIMEOUT_SECONDS, 60)}s",
        "-p",
        prompt,
    ]
    if VOICE_CONVERSATION_ID:
        agy_args.extend(["--conversation", VOICE_CONVERSATION_ID])

    if AGY_EXEC_MODE == "local":
        return agy_args, WORKSPACE_DIR

    remote_cmd = f"cd {shlex.quote(WORKSPACE_DIR)} && " + " ".join(shlex.quote(a) for a in agy_args)
    ssh_cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "ConnectTimeout=10",
    ]
    if HOST_SSH_KEY and os.path.exists(HOST_SSH_KEY):
        ssh_cmd.extend(["-i", HOST_SSH_KEY])
    ssh_cmd.extend([HOST_SSH_TARGET, remote_cmd])
    return ssh_cmd, None


async def invoke_agy(user_text: str) -> str:
    full_prompt = f"{VOICE_SYSTEM_PROMPT}\n\nЗапрос с колонки:\n{user_text}"
    cmd, cwd = build_agy_command(full_prompt)

    async with agy_lock:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=AGY_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            logger.error("agy timed out after %ss", AGY_TIMEOUT_SECONDS)
            return "Не уложился во время ожидания, проверь статус в Telegram."

    output = stdout.decode("utf-8", errors="replace").strip()
    err = stderr.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0 and not output:
        logger.error("agy failed (rc=%s): %s", proc.returncode, err[:500])
        return "Произошла ошибка при обращении к Джуде."
    return output or "Готово."


async def send_telegram_mirror(user_text: str, raw_reply: str) -> None:
    if not (TG_MIRROR_ENABLED and TG_BOT_TOKEN and TG_CHAT_ID):
        return
    msg = f"🎙 [Алиса -> Джуда]\nЗапрос: {user_text}\n\nОтвет: {raw_reply}"
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(url, json={"chat_id": TG_CHAT_ID, "text": msg[:4000]})
    except Exception as exc:
        logger.warning("Telegram mirror failed: %s", exc)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "mode": AGY_EXEC_MODE}


@app.get("/v1/models", dependencies=[Depends(verify_token)])
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model", "created": 1732900000, "owned_by": "alice-judah"}],
    }


@app.post("/v1/chat/completions", dependencies=[Depends(verify_token)])
async def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
    user_text = extract_user_text(req.messages)
    if not user_text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No user message found")

    logger.info("Voice request: %s", user_text[:120])
    raw_reply = await invoke_agy(user_text)
    tts_reply = clean_for_tts(raw_reply)
    asyncio.create_task(send_telegram_mirror(user_text, raw_reply))

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model or MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": tts_reply},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
