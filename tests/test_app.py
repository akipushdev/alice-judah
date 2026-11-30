"""Unit tests for multi-tenant alice-judah OpenAI voice bridge."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import app.main as main_mod

TEST_TENANTS = [
    {
        "tenant_id": "78694706",
        "name": "Alex",
        "token": "token-alex",
        "workspace_dir": "/home/agent/ai/engram",
        "tg_chat_id": "78694706",
    },
    {
        "tenant_id": "1615290892",
        "name": "Alexa",
        "token": "token-alexa",
        "workspace_dir": "/home/agent/data/judah/users/1615290892",
        "tg_chat_id": "",
    },
]

main_mod.TENANTS_BY_TOKEN = main_mod.load_tenants(
    __import__("json").dumps(TEST_TENANTS)
)
client = TestClient(main_mod.app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert res.json()["tenants"] == 2


def test_models_requires_valid_tenant_token():
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    res = client.get("/v1/models", headers={"Authorization": "Bearer token-alex"})
    assert res.status_code == 200
    assert res.json()["data"][0]["id"] == "judah-alice"


def test_clean_for_tts():
    raw = "**Готово**, записал в [notes.md](file:///tmp/notes.md). Детали: https://example.com `ok`"
    assert main_mod.clean_for_tts(raw) == "Готово, записал в notes.md. Детали: ok"


def test_routing_by_token_and_tg_split():
    main_mod.TG_BOT_TOKEN = "bot-secret"
    captured = {}

    async def fake_invoke(tenant, user_text, history_lines=None):
        captured["tenant_id"] = tenant.tenant_id
        captured["workspace"] = tenant.workspace_dir
        return '```json\n{"voice_text": "Отправил в Telegram.", "telegram_text": "**Полный** отчёт"}\n```'

    mirror_mock = AsyncMock()
    with (
        patch.object(main_mod, "invoke_agy", side_effect=fake_invoke),
        patch.object(main_mod, "send_telegram_mirror", new=mirror_mock),
    ):
        res = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer token-alex"},
            json={"model": "judah-alice", "messages": [{"role": "user", "content": "Пришли план"}]},
        )
    assert res.status_code == 200
    assert captured["tenant_id"] == "78694706"
    assert captured["workspace"] == "/home/agent/ai/engram"
    assert res.json()["choices"][0]["message"]["content"] == "Отправил в Telegram."
    mirror_mock.assert_awaited_once()
    assert mirror_mock.await_args.args[2] == "**Полный** отчёт"


def test_tenant_without_tg_chat_id_skips_telegram():
    main_mod.TG_BOT_TOKEN = "bot-secret"
    captured = {}

    async def fake_invoke(tenant, user_text, history_lines=None):
        captured["tenant_id"] = tenant.tenant_id
        captured["workspace"] = tenant.workspace_dir
        return '{"voice_text": "Короткий ответ.", "telegram_text": null}'

    mirror_mock = AsyncMock()
    with (
        patch.object(main_mod, "invoke_agy", side_effect=fake_invoke),
        patch.object(main_mod, "send_telegram_mirror", new=mirror_mock),
    ):
        res = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer token-alexa"},
            json={"model": "judah-alice", "messages": [{"role": "user", "content": "Привет"}]},
        )
    assert res.status_code == 200
    assert captured["tenant_id"] == "1615290892"
    assert captured["workspace"] == "/home/agent/data/judah/users/1615290892"
    assert res.json()["choices"][0]["message"]["content"] == "Короткий ответ."
    mirror_mock.assert_not_awaited()


def test_plain_text_fallback():
    voice, tg = main_mod.parse_agent_response("**Обычный** текст без JSON", has_tg=True)
    assert voice == "Обычный текст без JSON"
    assert tg == ""


def test_null_telegram_text_skips_telegram_even_when_configured():
    main_mod.TG_BOT_TOKEN = "bot-secret"

    async def fake_invoke(tenant, user_text, history_lines=None):
        return '{"structured_output": {"voice_text": "Тринадцать.", "telegram_text": null}}'

    mirror_mock = AsyncMock()
    with (
        patch.object(main_mod, "invoke_agy", side_effect=fake_invoke),
        patch.object(main_mod, "send_telegram_mirror", new=mirror_mock),
    ):
        res = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer token-alex"},
            json={"model": "judah-alice", "messages": [{"role": "user", "content": "Сколько будет 5 + 8"}]},
        )
    assert res.status_code == 200
    assert res.json()["choices"][0]["message"]["content"] == "Тринадцать."
    mirror_mock.assert_not_awaited()


def test_dialogue_history_passed_to_agy():
    captured = {}

    async def fake_invoke(tenant, user_text, history_lines=None):
        captured["user_text"] = user_text
        captured["history"] = history_lines
        return "Сократил до двух пунктов."

    with (
        patch.object(main_mod, "invoke_agy", side_effect=fake_invoke),
        patch.object(main_mod, "send_telegram_mirror", new=AsyncMock()),
    ):
        res = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer token-alex"},
            json={
                "model": "judah-alice",
                "messages": [
                    {"role": "system", "content": "ignored"},
                    {"role": "user", "content": "Что у меня на сегодня?"},
                    {"role": "assistant", "content": "У тебя три задачи."},
                    {"role": "user", "content": "А теперь назови главную"},
                ],
            },
        )
    assert res.status_code == 200
    assert captured["user_text"] == "А теперь назови главную"
    assert captured["history"] == [
        "Пользователь: Что у меня на сегодня?",
        "Ассистент: У тебя три задачи.",
    ]


def test_prompt_loader_versions():
    from app.prompt_loader import load_prompt

    v1 = load_prompt("voice_system", "v1")
    assert v1.version == "1.0.0"
    assert "300 - 400" in v1.render()

    v2 = load_prompt("voice_system", "v2")
    assert v2.version == "2.0.0"
    rendered = v2.render(max_chars=450)
    assert "450" in rendered
    assert "VoiceAgentResponse" == v2.output_schema


def test_parse_agy_json_envelope_structured_output():
    envelope = (
        '{"conversation_id":"495dd19e-446f-4d9c-a7b5-906e017b6316",'
        '"status":"SUCCESS",'
        '"response":"{\\"telegram_text\\":null,\\"voice_text\\":\\"Тест прошёл успешно.\\"}\\n",'
        '"structured_output":{"telegram_text":"**Детали** в TG","voice_text":"**Тест** прошёл."}}'
    )
    voice, tg = main_mod.parse_agent_response(envelope, has_tg=True)
    assert voice == "Тест прошёл."
    assert tg == "**Детали** в TG"


def test_build_agy_command_json_schema():
    tenant = main_mod.TENANTS_BY_TOKEN["token-alex"]
    with patch.object(main_mod, "AGY_EXEC_MODE", "local"):
        cmd, _ = main_mod.build_agy_command(tenant, "Привет")
        assert "--output-format" in cmd
        assert "json" in cmd
        assert "--json-schema" in cmd
        assert main_mod.VOICE_RESPONSE_JSON_SCHEMA in cmd

        cmd_plain, _ = main_mod.build_agy_command(tenant, "Привет", use_json_schema=False)
        assert "--json-schema" not in cmd_plain


def test_session_persistence_and_auto_recovery(tmp_path):
    import asyncio
    import json

    sessions_path = tmp_path / "sessions.json"
    tenant = main_mod.TENANTS_BY_TOKEN["token-alex"]
    seen_cmds = []
    responses = [
        (0, json.dumps({"conversation_id": "conv-1", "status": "SUCCESS", "structured_output": {"voice_text": "Один"}}), "", False),
        (0, json.dumps({"conversation_id": "conv-1", "status": "SUCCESS", "structured_output": {"voice_text": "Два"}}), "", False),
        (1, json.dumps({"conversation_id": "conv-1", "status": "ERROR", "error": 'conversation "conv-1" not found'}), "", False),
        (0, json.dumps({"conversation_id": "conv-2", "status": "SUCCESS", "structured_output": {"voice_text": "Три"}}), "", False),
    ]

    async def fake_run(cmd, cwd, tenant_id):
        seen_cmds.append(cmd)
        return responses.pop(0)

    with (
        patch.object(main_mod, "SESSIONS_FILE", sessions_path),
        patch.object(main_mod, "AGY_EXEC_MODE", "local"),
        patch.object(main_mod, "_run_agy_subprocess", side_effect=fake_run),
    ):
        # 1st call: no --conversation, saves conv-1
        asyncio.run(main_mod.invoke_agy(tenant, "Первый"))
        assert "--conversation" not in seen_cmds[0]
        assert json.loads(sessions_path.read_text())["78694706"] == "conv-1"

        # 2nd call: uses --conversation conv-1
        asyncio.run(main_mod.invoke_agy(tenant, "Второй"))
        assert "--conversation" in seen_cmds[1]
        assert "conv-1" in seen_cmds[1]

        # 3rd call: conv-1 not found -> clears, retries without --conversation, saves conv-2
        asyncio.run(main_mod.invoke_agy(tenant, "Третий"))
        assert "--conversation" in seen_cmds[2]
        assert "--conversation" not in seen_cmds[3]
        assert json.loads(sessions_path.read_text())["78694706"] == "conv-2"


def test_session_reset_endpoint(tmp_path):
    import json

    sessions_path = tmp_path / "sessions.json"
    sessions_path.write_text(json.dumps({"78694706": "conv-old"}), encoding="utf-8")
    with patch.object(main_mod, "SESSIONS_FILE", sessions_path):
        res = client.post("/v1/sessions/reset", headers={"Authorization": "Bearer token-alex"})
        assert res.status_code == 200
        assert res.json()["status"] == "ok"
        assert "78694706" not in json.loads(sessions_path.read_text())
