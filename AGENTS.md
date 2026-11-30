# AGENTS.md - `alice-judah`

> Голосовой мост между Яндекс Станцией (`Quasar Bridge`) и Джудой (`agy` CLI + `engram`) на VPS.
> Работает **параллельно** с `agy-telegram-bridge`, не изменяя код Telegram-моста.

## 1. Правила разработки и SDLC
- Любая фича или изменение ведётся через `tasks/0000X_<slug>.md` (реестр в `tasks/00000_TASKS_INDEX.md`).
- Строгий цикл: `Requirements -> Spec & Plan -> Execution -> Verification`.
- Без подтверждения требований не переходим к написанию кода.
- В текстах и комментариях не использовать длинное тире (`—`), использовать ` - `.
- Секреты (`VOICE_API_TOKEN`, `TG_BOT_TOKEN`, ключи) хранить только в `.env` (в `.gitignore`), никогда не коммитить.
