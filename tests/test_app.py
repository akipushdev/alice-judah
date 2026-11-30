"""Unit tests for alice-judah OpenAI voice bridge."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import app.main as main_mod

main_mod.VOICE_API_TOKEN = "test-secret"
client = TestClient(main_mod.app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_models_requires_auth():
    assert client.get("/v1/models").status_code == 401
    res = client.get("/v1/models", headers={"Authorization": "Bearer test-secret"})
    assert res.status_code == 200
    assert res.json()["data"][0]["id"] == "judah-alice"


def test_clean_for_tts():
    raw = "**Готово**, записал в [notes.md](file:///tmp/notes.md). Детали: https://example.com `ok`"
    assert main_mod.clean_for_tts(raw) == "Готово, записал в notes.md. Детали: ok"


def test_chat_completions_strips_markdown():
    with (
        patch.object(main_mod, "invoke_agy", new=AsyncMock(return_value="**Привет**, всё `чисто`.")),
        patch.object(main_mod, "send_telegram_mirror", new=AsyncMock()),
    ):
        res = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-secret"},
            json={
                "model": "judah-alice",
                "messages": [{"role": "user", "content": "Что у меня на сегодня?"}],
            },
        )
    assert res.status_code == 200
    data = res.json()
    assert data["choices"][0]["message"]["content"] == "Привет, всё чисто."
