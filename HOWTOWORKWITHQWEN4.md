# HOWTOWORKWITHQWEN4 — Руководство по работе агентов с локальной Qwen 4 (FastQwen)

Этот файл — инструкция для любого облачного AI-агента (Antigravity, Claude Code, Codex и др.): **как перекладывать рутину, кодогенерацию, тесты, разбор логов и поиск документации на локальную `Qwen 4 35B-A3B`** в [FastQwen](file:///c:/Users/FoundersPC/Desktop/fastqwen), чтобы **экономить 50–70% облачных лимитов**.

## Что умеет локальная Qwen 4 на этом ПК
- **Интеллект в коде:** DeepSWE v1.1 = **61.8**, LiveCodeBench ≈ **77**, Terminal-Bench 4.1 = **21.2**. Отлично пишет Rust/Python/TypeScript/CUDA, юнит-тесты, рефакторинг, миграции, скрипты и разбор ошибок.
- **Скорость и окно:** **55–62 tok/s**, окно **65 536 токенов (64K)**, **0 байт износа SSD**, **0 расхода облачной квоты**.
- **Живой безлимитный интернет (Fast / Tor):** движок встроенно поддерживает `web_search` (Brave → DuckDuckGo → Bing → Wikipedia, без API-ключей и лимитов) и `fetch_url` (чистый HTML→Markdown до 14K символов), а также анонимный `Tor` режим (через локальный SOCKS5 `9050`/`9150`).
- **Нативный OpenAI Tool Calling:** сервер `http://127.0.0.1:8080/v1/chat/completions` понимает стандартные `tools` и `tool_calls`.

---

## Оптимальное разделение труда (экономия облачных лимитов)

1. **Облачный агент (ты, оркестратор):**
   - проектирует архитектуру и границы модулей;
   - пишет краткий пошаговый план + JSON/CLI задания для Qwen 4;
   - проверяет итоговый diff, запускает компиляцию/тесты, фиксит точечные стыки.
2. **Локальная Qwen 4 (`qwen4_worker.py`):**
   - **написание новых модулей/файлов целиком** по чёткой спецификации (`--strip-fences --out ...`);
   - **массовый рефакторинг по списку файлов** через `batch <plan.json>` с общим префиксом;
   - **генерация юнит- и интеграционных тестов**;
   - **чтение длинных логов / дампов ошибок** до ~30K–50K токенов;
   - **быстрый веб-поиск свежих доков фреймворков** (`--web fast` или `--web tor`).

---

## 1. Проверка, запущен ли сервер FastQwen

```powershell
python c:\Users\FoundersPC\Desktop\fastqwen\tools\qwen4_worker.py health
```

Если сервер оффлайн — можно поднять его в фоне (или попросить пользователя запустить [start.bat](file:///c:/Users/FoundersPC/Desktop/fastqwen/start.bat)):
```powershell
c:\Users\FoundersPC\Desktop\fastqwen\target\release\fastqwen.exe serve --port 8080 --ctx 65536 --think --mtp --draft-k 1
```

---

## 2. Одиночный вызов (`ask`)

**Для генерации файла кода по спецификации и контексту (быстрый режим `low`):**
```powershell
python c:\Users\FoundersPC\Desktop\fastqwen\tools\qwen4_worker.py ask `
  --effort low --temp 0.35 --top-k 5 --min-p 0.35 `
  --context-files src/types.ts src/api.ts `
  --system "Output ONLY complete valid TypeScript code with no explanation or markdown." `
  --prompt "Implement helper function filterActiveCards(cards)..." `
  --strip-fences --out src/helpers.ts
```

**Для поиска свежей документации в сети на лету (`--web fast` или `--web tor`):**
```powershell
python c:\Users\FoundersPC\Desktop\fastqwen\tools\qwen4_worker.py ask `
  --effort high --web fast --temp 0.60 `
  --prompt "Find the latest reqwest 0.12 rustls + socks5 proxy builder API example and show exact Cargo.toml features."
```

---

## 3. Пакетный прогон плана с KV-кэшем префикса (`batch`)

Движок **FastQwen кэширует KV + 30 GDN-слоёв для общего префикса промпта (`prefill_cached`)**.
Если передавать общий контекст репозитория в `shared_system` / `shared_context_files`, а меняющуюся задачу — в конце каждого шага, **каждый следующий шаг в плане стартует за ~0.1–0.3 с** без пересчёта общего контекста!

Создай временный файл `plan.json` (например в scratch-папке) и прогони:
```json
{
  "shared_system": "You are an expert Rust/TS developer working cleanly on this codebase. Return ONLY raw file content unless asked otherwise.",
  "shared_context_files": [
    "src/types.ts",
    "src/ffi.rs"
  ],
  "defaults": {
    "effort": "low",
    "web": "off",
    "temp": 0.4,
    "top_k": 5,
    "min_p": 0.35,
    "strip_fences": true
  },
  "tasks": [
    {
      "id": "unit-tests",
      "prompt": "Write comprehensive unit tests for module X covering edge cases...",
      "out": "tests/module_x_test.rs"
    },
    {
      "id": "helper-module",
      "effort": "high",
      "web": "fast",
      "prompt": "Look up crate Y docs if needed and write src/adapter.rs...",
      "out": "src/adapter.rs"
    }
  ]
}
```
Запуск:
```powershell
python c:\Users\FoundersPC\Desktop\fastqwen\tools\qwen4_worker.py batch plan.json
```

---

## Рекомендуемые пресеты параметров

| Задача | `--effort` | `--temp` | `--top-k` | `--min-p` | `--web` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Шаблонный код, тесты, рефактор** | `low` (или `off`) | `0.35–0.45` | `5` | `0.35` | `off` |
| **Сложный алгоритм / дебаг** | `high` | `0.50–0.60` | `5` | `0.35` | `off` / `fast` |
| **Поиск доков, API, версий в сети** | `high` | `0.60` | `5` | `0.35` | `fast` (или `tor`) |
| **Русский текст без каши** | `high` | `0.55–0.60` | `5` | `0.35` | по задаче |

## Важные правила верификации
1. После генерации кода через `Qwen 4` **всегда** прогоняй локальную проверку (`cargo check`, `tsc`, `pytest`, `npm run build` и т.п.) перед отчётом пользователю.
2. Не передавай `max_tokens < 2048` для `effort=high`/`xhigh`, иначе мышление займёт большую часть бюджета (сервер автоматически оставляет резерв под ответ, но лучше давать `4096–16384`).
3. Для максимального попадания в KV-кэш в `batch` держи `effort` одинаковым в рамках одного батча (т.к. `Reasoning effort is set to ...` стоит в самом начале промпта).
