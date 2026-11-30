"""alice-judah FastAPI OpenAI-compatible multi-tenant voice bridge for Yandex Station."""

from __future__ import annotations

import asyncio
from collections import defaultdict
import json
import logging
import os
from pathlib import Path
import re
import shlex
import time
import uuid
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.prompt_loader import load_prompt

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("alice-judah")

AGY_EXEC_MODE = os.getenv("AGY_EXEC_MODE", "ssh").strip().lower()
HOST_SSH_TARGET = os.getenv("HOST_SSH_TARGET", "agent@host.docker.internal").strip()
HOST_SSH_KEY = os.getenv("HOST_SSH_KEY", "/app/keys/id_ed25519").strip()
AGY_PATH = os.getenv("AGY_PATH", "/home/agent/.local/bin/agy").strip()
AGY_TIMEOUT_SECONDS = int(os.getenv("AGY_TIMEOUT_SECONDS", "180"))
VOICE_SYSTEM_PROMPT_VERSION = os.getenv("VOICE_SYSTEM_PROMPT_VERSION", "v2").strip()
VOICE_MAX_CHARS = int(os.getenv("VOICE_MAX_CHARS", "450"))
TG_BOT_TOKEN = os.getenv("TG_BOT_TOKEN", "").strip()
SESSIONS_FILE = Path(os.getenv("SESSIONS_FILE", "/app/data/sessions.json"))

MODEL_ID = "judah-alice"

PROMPT_TEMPLATE = load_prompt("voice_system", version=VOICE_SYSTEM_PROMPT_VERSION)
DEFAULT_VOICE_SYSTEM_PROMPT = PROMPT_TEMPLATE.render(max_chars=VOICE_MAX_CHARS)

app = FastAPI(title="alice-judah", version="0.2.0")
security = HTTPBearer(auto_error=False)
tenant_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


class TenantConfig(BaseModel):
    tenant_id: str
    name: str
    token: str
    workspace_dir: str
    conversation_id: str = ""
    tg_chat_id: str = ""
    system_prompt: str = ""


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[ChatMessage] = Field(default_factory=list)
    stream: bool = False


class VoiceAgentResponse(BaseModel):
    voice_text: str
    telegram_text: str | None = None


VOICE_RESPONSE_JSON_SCHEMA = json.dumps(
    VoiceAgentResponse.model_json_schema(),
    ensure_ascii=False,
    separators=(",", ":"),
)


def load_tenants(raw_json: str | None = None) -> dict[str, TenantConfig]:
    """Parse TENANTS_JSON into a {token: TenantConfig} lookup table."""
    raw = (raw_json if raw_json is not None else os.getenv("TENANTS_JSON", "")).strip()
    if not raw:
        return {}
    items = json.loads(raw)
    if not isinstance(items, list):
        raise ValueError("TENANTS_JSON must be a JSON array")
    by_token: dict[str, TenantConfig] = {}
    for item in items:
        cfg = TenantConfig(**item)
        if not cfg.token or not cfg.tenant_id or not cfg.workspace_dir:
            raise ValueError("Each tenant requires tenant_id, token, and workspace_dir")
        by_token[cfg.token] = cfg
    return by_token


TENANTS_BY_TOKEN: dict[str, TenantConfig] = load_tenants()


def verify_tenant(credentials: HTTPAuthorizationCredentials | None = Depends(security)) -> TenantConfig:
    if not TENANTS_BY_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="TENANTS_JSON is not configured",
        )
    if credentials is None or credentials.credentials not in TENANTS_BY_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing Bearer token",
        )
    return TENANTS_BY_TOKEN[credentials.credentials]


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return " ".join(parts).strip()
    return ""


def extract_dialogue(messages: list[ChatMessage]) -> tuple[str, list[str]]:
    """Return (latest_user_text, prior_history_lines) from OpenAI messages array."""
    last_user_idx = -1
    last_user_text = ""
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].role == "user":
            text = _message_text(messages[idx].content)
            if text:
                last_user_idx = idx
                last_user_text = text
                break
    if last_user_idx < 0:
        return "", []

    history_lines: list[str] = []
    for msg in messages[:last_user_idx]:
        if msg.role not in ("user", "assistant"):
            continue
        text = _message_text(msg.content)
        if not text:
            continue
        label = "Пользователь" if msg.role == "user" else "Ассистент"
        history_lines.append(f"{label}: {text}")
    return last_user_text, history_lines


def clean_for_tts(text: str) -> str:
    """Strip Markdown, file links, and URLs so Alice TTS reads text naturally."""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[`*_#>~]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _format_parsed_response(parsed: VoiceAgentResponse, has_tg: bool) -> tuple[str, str]:
    voice_clean = clean_for_tts(parsed.voice_text)
    if not has_tg:
        return voice_clean, ""
    tg_body = (parsed.telegram_text or "").strip()
    return voice_clean, tg_body


def parse_agent_response(raw_reply: str, has_tg: bool) -> tuple[str, str]:
    """Parse agy JSON envelope / structured Pydantic JSON with plain-text fallback."""
    candidate = raw_reply.strip()

    try:
        envelope = json.loads(candidate)
    except Exception:
        envelope = None

    if isinstance(envelope, dict):
        if isinstance(envelope.get("structured_output"), dict):
            try:
                parsed = VoiceAgentResponse.model_validate(envelope["structured_output"])
                return _format_parsed_response(parsed, has_tg)
            except Exception:
                pass
        if isinstance(envelope.get("response"), str):
            candidate = envelope["response"].strip()

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, flags=re.S)
    if fence_match:
        candidate = fence_match.group(1).strip()
    elif not candidate.startswith("{"):
        brace_match = re.search(r"(\{.*\})", candidate, flags=re.S)
        if brace_match:
            candidate = brace_match.group(1).strip()

    try:
        parsed = VoiceAgentResponse.model_validate_json(candidate)
        return _format_parsed_response(parsed, has_tg)
    except Exception:
        logger.debug("Fallback to plain text response parsing")
        voice_clean = clean_for_tts(raw_reply)
        return voice_clean, ""


def _load_sessions() -> dict[str, str]:
    try:
        if not SESSIONS_FILE.exists():
            return {}
        data = json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items() if k and v} if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Failed to read sessions file %s: %s", SESSIONS_FILE, exc)
        return {}


def _save_sessions(sessions: dict[str, str]) -> None:
    try:
        SESSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = SESSIONS_FILE.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(sessions, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(SESSIONS_FILE)
    except Exception as exc:
        logger.warning("Failed to write sessions file %s: %s", SESSIONS_FILE, exc)


def get_effective_conversation_id(tenant: TenantConfig) -> str | None:
    if tenant.conversation_id:
        return tenant.conversation_id
    return _load_sessions().get(tenant.tenant_id)


def save_tenant_conversation_id(tenant_id: str, conversation_id: str) -> None:
    if not conversation_id:
        return
    sessions = _load_sessions()
    if sessions.get(tenant_id) != conversation_id:
        sessions[tenant_id] = conversation_id
        _save_sessions(sessions)


def clear_tenant_conversation_id(tenant_id: str) -> None:
    sessions = _load_sessions()
    if tenant_id in sessions:
        sessions.pop(tenant_id, None)
        _save_sessions(sessions)


def _is_conversation_not_found(output: str, stderr_text: str) -> bool:
    combined = f"{output}\n{stderr_text}".lower()
    if "not found" in combined and "conversation" in combined:
        return True
    try:
        envelope = json.loads(output.strip())
    except Exception:
        return False
    if isinstance(envelope, dict) and envelope.get("status") == "ERROR":
        err_msg = str(envelope.get("error", "")).lower()
        return "conversation" in err_msg and "not found" in err_msg
    return False


def build_agy_command(
    tenant: TenantConfig,
    prompt: str,
    use_json_schema: bool | None = None,
    conversation_id: str | None = None,
) -> tuple[list[str], str | None]:
    """Build subprocess argv and optional cwd for the tenant's workspace."""
    if use_json_schema is None:
        use_json_schema = (
            not tenant.system_prompt.strip()
            and PROMPT_TEMPLATE.output_schema == "VoiceAgentResponse"
        )

    agy_args = [
        AGY_PATH,
        "--dangerously-skip-permissions",
        "--print-timeout",
        f"{max(AGY_TIMEOUT_SECONDS, 60)}s",
    ]
    if use_json_schema:
        agy_args.extend(["--output-format", "json", "--json-schema", VOICE_RESPONSE_JSON_SCHEMA])
    agy_args.extend(["-p", prompt])

    effective_conv_id = tenant.conversation_id if conversation_id is None else conversation_id
    if effective_conv_id:
        agy_args.extend(["--conversation", effective_conv_id])

    if AGY_EXEC_MODE == "local":
        return agy_args, tenant.workspace_dir

    remote_cmd = f"cd {shlex.quote(tenant.workspace_dir)} && " + " ".join(shlex.quote(a) for a in agy_args)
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


async def _run_agy_subprocess(cmd: list[str], cwd: str | None, tenant_id: str) -> tuple[int, str, str, bool]:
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
        logger.error("agy timed out after %ss (tenant=%s)", AGY_TIMEOUT_SECONDS, tenant_id)
        return -1, "", "", True
    output = stdout.decode("utf-8", errors="replace").strip()
    err = stderr.decode("utf-8", errors="replace").strip()
    return proc.returncode or 0, output, err, False


async def invoke_agy(tenant: TenantConfig, user_text: str, history_lines: list[str] | None = None) -> str:
    sys_prompt = tenant.system_prompt.strip() or DEFAULT_VOICE_SYSTEM_PROMPT
    if history_lines:
        history_block = "\n".join(history_lines)
        full_prompt = (
            f"{sys_prompt}\n\n"
            f"Недавняя история диалога с колонки ({tenant.name}, для контекста):\n{history_block}\n\n"
            f"Текущий запрос с колонки (отвечай именно на него):\n{user_text}"
        )
    else:
        full_prompt = f"{sys_prompt}\n\nЗапрос с колонки ({tenant.name}):\n{user_text}"

    async with tenant_locks[tenant.tenant_id]:
        conv_id = get_effective_conversation_id(tenant) or ""
        session_state = f"existing:{conv_id}" if conv_id else "new"
        logger.info(
            "agy start (tenant=%s [%s], workspace=%s, mode=%s, prompt=%s, session=%s)",
            tenant.tenant_id,
            tenant.name,
            tenant.workspace_dir,
            AGY_EXEC_MODE,
            VOICE_SYSTEM_PROMPT_VERSION if not tenant.system_prompt.strip() else "custom",
            session_state,
        )
        cmd, cwd = build_agy_command(tenant, full_prompt, conversation_id=conv_id)
        rc, output, err, timed_out = await _run_agy_subprocess(cmd, cwd, tenant.tenant_id)
        if timed_out:
            return "Не уложился во время ожидания."

        if conv_id and _is_conversation_not_found(output, err):
            logger.warning("Session not found (tenant=%s, conv=%s); creating new session", tenant.tenant_id, conv_id)
            clear_tenant_conversation_id(tenant.tenant_id)
            conv_id = ""
            cmd, cwd = build_agy_command(tenant, full_prompt, conversation_id="")
            rc, output, err, timed_out = await _run_agy_subprocess(cmd, cwd, tenant.tenant_id)
            if timed_out:
                return "Не уложился во время ожидания."

    if rc != 0 and not output:
        logger.error("agy failed (tenant=%s rc=%s): %s", tenant.tenant_id, rc, err[:500])
        return "Произошла ошибка при обработке запроса."

    try:
        envelope = json.loads(output)
    except Exception:
        envelope = None

    if isinstance(envelope, dict) and envelope.get("status") == "SUCCESS":
        new_conv_id = str(envelope.get("conversation_id") or "").strip()
        if new_conv_id and not tenant.conversation_id and new_conv_id != conv_id:
            save_tenant_conversation_id(tenant.tenant_id, new_conv_id)
            logger.info("New session saved (tenant=%s, conv=%s)", tenant.tenant_id, new_conv_id)
        dur = envelope.get("duration_seconds")
        logger.info(
            "agy completed (tenant=%s, conv=%s, duration=%s)",
            tenant.tenant_id,
            new_conv_id or "-",
            f"{dur:.2f}s" if isinstance(dur, (int, float)) else "-",
        )

    return output or "Готово."


async def send_telegram_mirror(tenant: TenantConfig, user_text: str, tg_text: str) -> None:
    if not (TG_BOT_TOKEN and tenant.tg_chat_id and tg_text):
        return
    msg = f"🎙 Алиса\nЗапрос: {user_text}\n\nОтвет: {tg_text}"
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(url, json={"chat_id": tenant.tg_chat_id, "text": msg[:4000]})
        logger.info("Telegram sent (tenant=%s, chat_id=%s)", tenant.tenant_id, tenant.tg_chat_id)
    except Exception as exc:
        safe_err = str(exc).replace(TG_BOT_TOKEN, "***") if TG_BOT_TOKEN else str(exc)
        logger.warning("Telegram mirror failed (tenant=%s): %s", tenant.tenant_id, safe_err)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "mode": AGY_EXEC_MODE, "tenants": len(TENANTS_BY_TOKEN)}


@app.get("/v1/models", dependencies=[Depends(verify_tenant)])
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model", "created": 1732900000, "owned_by": "alice-judah"}],
    }


@app.post("/v1/sessions/reset")
async def reset_session(tenant: TenantConfig = Depends(verify_tenant)) -> dict[str, Any]:
    clear_tenant_conversation_id(tenant.tenant_id)
    logger.info("Session reset (tenant=%s)", tenant.tenant_id)
    return {"status": "ok", "tenant_id": tenant.tenant_id}


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    tenant: TenantConfig = Depends(verify_tenant),
) -> dict[str, Any]:
    user_text, history_lines = extract_dialogue(req.messages)
    if not user_text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No user message found")

    logger.info("Voice request (tenant=%s, history=%d): %s", tenant.tenant_id, len(history_lines), user_text[:120])
    raw_reply = await invoke_agy(tenant, user_text, history_lines=history_lines)
    has_tg = bool(TG_BOT_TOKEN and tenant.tg_chat_id)
    tts_reply, tg_text = parse_agent_response(raw_reply, has_tg=has_tg)
    if has_tg and tg_text:
        asyncio.create_task(send_telegram_mirror(tenant, user_text, tg_text))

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
