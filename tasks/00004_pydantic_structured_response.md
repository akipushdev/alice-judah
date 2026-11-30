# Task 00004: Строгий Pydantic JSON ответ вместо `---TG---` и условие Git

- **Статус:** `DONE`
- **Фаза SDLC:** `Phase 4: Verification`

## 1. Изменения
1. В `DEFAULT_VOICE_SYSTEM_PROMPT`:
   - Правило Git-синхронизации применяется **только если текущая рабочая папка является Git-репозиторием** (есть `.git`).
   - Ответ модели всегда запрашивается в формате строгого JSON (`{"voice_text": "...", "telegram_text": "... или null"}`).
2. В `app/main.py`:
   - Добавлена Pydantic-модель `VoiceAgentResponse(voice_text: str, telegram_text: str | None = None)`.
   - Функция `parse_agent_response(raw_reply)` извлекает JSON (включая блок ```` ```json ... ``` ````) и валидирует через `VoiceAgentResponse.model_validate(...)`, с безопасным текстовым fallback на случай невалидного вывода.
3. Покрыто тестами в `tests/test_app.py`.
