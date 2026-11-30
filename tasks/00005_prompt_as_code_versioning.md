# Task 00005: Prompt-as-Code (`prompts/` + версионирование)

- **Статус:** `DONE`
- **Фаза SDLC:** `Phase 4: Verification`

## 1. Изменения
1. Создана папка `prompts/` с реестром изменений `prompts/README.md` и версиями `prompts/voice_system/v1.md` (архив из `c6d9c6c`) и `prompts/voice_system/v2.md` (текущая боевая версия).
2. Добавлен `app/prompt_loader.py` (чтение Markdown + YAML Frontmatter + проверка обязательных переменных).
3. В `app/main.py` удалён захардкоженный текст промпта; загрузка управляется через `VOICE_SYSTEM_PROMPT_VERSION` (по умолчанию `v2`) и `VOICE_MAX_CHARS` (по умолчанию `450`).
4. Обновлены `Dockerfile`, `docker-compose.yml`, `requirements.txt` (`pyyaml`) и `tests/test_app.py`.
