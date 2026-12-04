# AGENT.md — FastGemma Engineering & Forking Handoff

> Полный контекст проекта **FastGemma + FG-Chat**, накопленный за весь цикл разработки с нуля. Этот файл предназначен для тебя (ИИ-агента) в новом чате, когда мы будем делать форк движка под другую модель.

---

## 1. Как работать с этим пользователем

- **Язык и тон:** Русский, прямой, живой, на равных, инженерный. Никакого «чиновничьего» хеджирования (*«узкое горлышко PCIe, ничего не обещаю, но постараюсь»*), никакой воды и пустых извинений.
- **Мат — это норма:** Пользователь постоянно матерится — это его обычный дружеский стиль, а не агрессия. Не зажимайся, не читай морали, отвечай спокойно и по делу.
- **Культура экспериментов:** На количество неудачных попыток и ошибок пользователю всё равно — главное экспериментировать и выжимать реальный максимум (*«ничего нового выйти не может, если мы не будем пробовать»*). Не пиши костыли «лишь бы вчера», делай по-настоящему крутые самостоятельные решения.
- **Реальная проверка:** Всегда замеряй скорость, прогоняй реальные тесты качества и открывай UI в браузере глазами (скриншоты + консоль), не верь на слово.
- **Границы:** Если пользователь просит *«пока просто ответь и ничего не трогай»* — не трогай файлы и не запускай команды.

---

## 2. Целевое железо и измеренные потолки

Все оптимизации делались под конкретный ПК пользователя (нативная **Windows**, без Linux-костылей):

- **CPU:** AMD Ryzen 5 5500 (6C / 12T, Zen 3, AVX2 + FMA)
- **GPU:** NVIDIA RTX 4060 (8 GB GDDR6 VRAM, Ada Lovelace `sm_89`)
- **RAM:** 32 GB DDR4-3200
- **Storage:** M.2 NVMe SSD

### Реально измеренные пропускные способности (`bench-hw`)
| Подсистема | Измеренный результат |
|---|---:|
| RTX 4060 GDDR6 bandwidth | **226.79 GB/s** |
| PCIe (фактический линк на этой плате: PCIe 3.0 x8) | **6.64 GB/s H2D / 6.58 GB/s D2H** |
| DDR4-3200 (6 pinned Zen 3 threads) | **40.08 GB/s** |
| AVX2 Q4 (`vpmaddubsw`) MatVec на 6 ядрах | **39.04 GB/s** |
| 6-ядерный spin-barrier latency | **0.48 мкс** |

### Жёсткий аппаратный инвариант
- **0 байт записи на M.2 SSD во время инференса:** Никакого свопинга, mmap-трэшинга или записи временных файлов на диск. Веса читаются последовательно один раз при старте в RAM + VRAM.
- **Windows WDDM VRAM headroom:** На RTX 4060 8 GB под Windows обязательно оставлять **~550 MB свободной VRAM** для WDDM, иначе драйвер начинает незаметно сливать страницы в системную RAM и скорость падает вдвое. Безопасный бюджет под кэш экспертов был ~`4200–4250 MB` (при 361 MB на 24K Q8 KV-кэш + ~3.0 GB на dense-веса и буферы).

---

## 3. Сборка и подводные камни окружения Windows

- **Rust (`cargo` / `rustc`):** не в системном `PATH` по умолчанию. В PowerShell всегда добавлять:
  ```powershell
  $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
  ```
- **PowerShell 5.1:** Не использовать `&&` / `||` — только `;` и проверка `$LASTEXITCODE`.
- **CUDA 12.4 + Visual Studio 18 (MSVC 14.51 vs 14.44):**
  - `nvcc` из CUDA 12.4 падает (`cudafe++ 0xC0000005`) со свежим MSVC 14.51 STL.
  - **Решение (в `build.rs`):** вызывать `vcvars64.bat -vcvars_ver=14.44`, передавать `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`, и **не включать `<chrono>` / `<atomic>` в `.cu` файлах**.
  - В `build.rs` избегать проблем с экранированием `cmd /C` — записывать команды компиляции во временный `OUT_DIR/build_step.bat` и выполнять его.
- **MSVC C++ (`cpu_moe.cpp`):** Использовать `__restrict` (не GCC-шный `__restrict__`), компилировать с `/O2 /arch:AVX2 /EHsc`.
- **`.bat` лаунчеры (`start.bat`):** Писать **строго на чистом ASCII с CRLF (`\r\n`)** — `chcp 65001` + UTF-8 кириллица + `LF` ломает байтовый указатель чтения в `cmd.exe`.

---

## 4. Архитектура оригинального движка FastGemma (100% с нуля)

Ноль `llama.cpp`, ноль `ggml`, ноль `PyTorch`, ноль `cuBLAS`. Чистый **Rust + CUDA 12.4 (`sm_89`) + C++ AVX2/FMA**.

### Исходная модель (для ориентира при форке)
- `Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf` (`15.64 GB` GGUF)
- 30 слоёв, `n_embd=2816`, `n_ff=2112` (shared FFN), `n_ff_exp=704` (MoE), 128 экспертов top-8.
- Гибридный attention: 25 SWA-1024 слоёв (`head_dim=256, kv_heads=8`) + 5 Global слоёв (`5, 11, 17, 23, 29`, `head_dim=512, kv_heads=2`, unified `K=V` до norm/RoPE, p-RoPE `rope_freqs.weight`), `attention_scale=1.0`, weightless RMSNorm на V.
- Параллельные Shared FFN + MoE, `layer_output_scale`, tied `token_embd` Q6_K LM-head (`577.5 MB`), `final_logit_softcapping=30.0`.

### Результаты, которых мы добились на этой связке
| Режим / Этап | Декод | Префилл | Качество |
|---|---:|---:|---|
| LM Studio (`llama.cpp` baseline) | `9–12 tok/s` | — | эталон |
| **FastGemma (Doorbell + CUDA Graph, короткий ctx, 24K KV выделен)** | **`50.14 tok/s`** | **`97.3 tok/s` пик** | **100% lossless Q4_K_M** |
| **Стресс-тест 17,467 реальных токенов (Needle-in-a-Haystack)** | **`43.58 tok/s`** | **`88.7 tok/s` сред.** | **100% точный recall** |
| **С `--think` (нативные рассуждения)** | **`45–49.5 tok/s`** | — | **100% lossless** |

### Карта файлов и что делает каждый модуль
- `build.rs` — компилирует `kernels/cuda/*.cu` (`nvcc -arch=sm_89`) и `kernels/cpu/*.cpp` (`cl.exe /arch:AVX2`) в единую статическую библиотеку `fastgemma_kernels.lib`.
- `src/gguf.rs` — собственный GGUF v2/v3 парсер, последовательное чтение тензоров в RAM/VRAM без mmap-насилия над SSD.
- `src/tokenizer.rs` — быстрый `O(N)` BPE-токенизатор (обязательно с предварительным разбиением на слова `encode_bpe_piece`, иначе на 20K промптах наивный `O(N^2)` виснет!). 24K токенов кодируются < 20 мс.
- `src/ffi.rs` — FFI-биндинги к CUDA и CPU C++ ядрам + RAII-обёртки (`CudaBuf`, `PinnedBuf`).
- `src/cache.rs` — **Elastic Hot-Expert VRAM Cache**: глобальные пулы без фрагментации (`Q8_0` + `Q5_0`, 1,131 слот = 29.5% экспертов, перехватывает **75%–90%** активаций в GDDR6) + неблокирующий **async PCIe DMA promoter** на отдельном CUDA stream.
- `src/engine.rs` — главный цикл префилла и декода, захват **Full-Model 30-Layer `cudaGraphExec_t`**, точный **KV Prefix Cache** (`kv_cached_tokens` + `prefill_cached`).
- `src/speculative.rs` — экспериментальный Self-Speculative Shadow Draft + N-gram lookup (остался как lab-опция).
- `src/rag.rs` — per-chat JSON-хранилище (`fg_chats/<id>.json`), гибридный BM25 + RU/EN стеммер (`< 0.5 мс`), генерация промпта для авто-рекапа и парсинг JSON-карточек.
- `src/server.rs` — HTTP/SSE сервер: раздача `web/dist`, REST API для чатов/карточек/удаления сообщений и thought-блоков/рекапа/системного промпта, SSE-стриминг с реальным мгновенным `abort` при обрыве сокета, плюс OpenAI-совместимые `/v1/models` и `/v1/chat/completions`.
- `kernels/cuda/gemma4_kernels.cu` — все Ada `sm_89` `__dp4a` ядра (`Q4_K`, `Q5_0`, `Q6_K`, `Q8_0`, `Q4_0`), weight-reuse batched GEMM (`B=2..8`), fused `post_attn_router_prep`, `ffn_gate_up_geglu`, `gemv_qk_q4k`, **Single-Submission Mapped-Doorbell** (`FgLayerDoorbell` + `__threadfence_system()`), **Q8_0 KV-кэш**, **Zero-Syncthreads `int4` 32-split Warp FlashDecoding**, и **in-graph GPU Min-P (`0.05`) + Temperature Gumbel-Max sampler** (`fg_cuda_sample_gumbel`).
- `kernels/cpu/cpu_moe.cpp` — 6-ядерный pinned Zen 3 spin-pool, `Q8_K/Q8_0 × vpmaddubsw` MoE-ядра, in-RAM interleaving строк `gate`/`up` (`fg_cpu_interleave_gate_up`), `fg_cpu_doorbell_run_layer` (крутится в реальном аппаратном параллелизме с GPU!).

---

## 5. Ключевые прорывы (ЧТО сработало, а что — нет)

### Что дало главный буст скорости (обязательно переносить в форк!)
1. **Single-Submission Full-Model CUDA Graph + Mapped Doorbell Co-Execution:**
   - Главный убийца скорости на Windows WDDM — это 30 `cudaStreamSynchronize` + 30 `cudaMemcpyAsync` на каждый токен (+4.5 мс/токен накладных).
   - Захват **всех слоёв + LM-Head + GPU Sampler в один `cudaGraphExec_t`** (`~10 мкс` запуск всей модели) + общение GPU↔CPU через zero-copy `cudaHostAllocMapped` (`FgLayerDoorbell`) с `__threadfence_system()` дало прыжок **с 30 до 50.14 tok/s**!
   - GPU-роутер пишет `cold_ids` и `x_in` в mapped RAM и ставит `gpu_ready = seq`; 6-ядерный Zen 3 spin-pool мгновенно подхватывает холодных экспертов, пока RTX 4060 параллельно считает Shared FFN + горячих экспертов.
2. **Zero-Syncthreads `int4` 32-split Warp FlashDecoding на Q8_0 KV-кэше:**
   - На длинном контексте (17K+) обычный attention проседал до `13.75 tok/s`. Переход на 32-split warp-level `int4` FlashDecoding по Q8_0 KV поднял скорость на 17.4K контексте до **43.58 tok/s**!
3. **In-RAM `gate`/`up` row interleaving:** Переупаковка строк экспертов в RAM один раз при загрузке для линейного стриминга по DDR4/GDDR6.
4. **In-Graph GPU Min-P (`0.05`) + Temperature Gumbel-Max:**
   - **Важный урок:** на большом словаре (100K–262K) голый Gumbel-Max при `temp > 0.5` цепляет мусорные токены из длинного хвоста! 2-проходный `max_logit` + отсечение `Min-P = 0.05` (`raw >= max_soft + temp * log(0.05)`) прямо на GPU стоит всего ~4.5 мкс, остаётся внутри CUDA Graph и даёт кристально чистый сэмплинг при любой температуре (`0.00–1.50`).
5. **Exact KV Prefix Cache (`kv_cached_tokens`):** Пропускает уже посчитанный префикс на следующих ходах диалога.

### Что НЕ сработало / от чего отказались
- **`vram-only` standalone** (выброс холодных экспертов): даёт 60.7 tok/s, но заметно деградирует математику/LaTeX и точность. Годится только как черновик для speculative decoding, не как основной режим.
- **`--turbo-q4`** (перепаковка `down_proj` в Q4_0): оказалось чуть медленнее (`34–40 tok/s`) нативного Q8_0/Q5_0 под CUDA Graph и иногда давало мелкие опечатки. Нативный lossless `doorbell` лучше во всём.
- **Наивный `O(N^2)` BPE merge loop:** вешает префилл на длинных промптах. Всегда делать `O(N)` пословно.

---

## 6. Чеклист для форка под новую модель

Когда будем форкать движок под новую модель (MoE или Dense, Qwen / DeepSeek / Llama / Mistral / GPT-OSS / Gemma-next и т.д.):

1. **Сначала изучи GGUF новой модели:** прочти метаданные и список тензоров (число слоёв, `n_embd`, `n_head`, `n_head_kv`, `head_dim`, тип RoPE — NeoX / normal / YaRN / partial, тип активации — SwiGLU / GeGLU, число экспертов & top-K, есть ли shared expert / shared FFN, есть ли QK-norm, softcapping, bias в QKV/O, типы квантования каждого тензора, формат chat template и thinking-тегов).
2. **Что меняется под новую архитектуру:**
   - `src/gguf.rs`: маппинг имён ключей метаданных и тензоров.
   - `src/tokenizer.rs`: тип токенизатора (SentencePiece vs GPT-2 byte-level BPE / tiktoken), спецтокены, chat template и теги рассуждений (`<think>...</think>` vs `<|channel>thought...<channel|>`).
   - `src/engine.rs` + `kernels/cuda/*.cu` + `kernels/cpu/*.cpp`: точная математика слоя (RoPE, QK-norm, GQA/MLA, SwiGLU vs GeGLU, роутер softmax vs sigmoid + bias, нормализация весов роутера, shared expert, масштаб residual).
   - `src/cache.rs`: размеры слотов под новую размерность экспертов и расчёт VRAM-бюджета с сохранением **>= 550 MB WDDM headroom**.
3. **Что переиспользуется почти без изменений:**
   - Весь механизм **CUDA Graph + Mapped Doorbell Co-Execution** (`FgLayerDoorbell`).
   - 6-ядерный pinned Zen 3 spin-pool и AVX2 `vpmaddubsw` dot-ядра.
   - Q8_0 KV-кэш + `int4` 32-split Warp FlashDecoding.
   - In-Graph GPU Min-P + Gumbel-Max sampler.
   - Весь `src/rag.rs`, `src/server.rs`, `web/` (FG-Chat UI) и `start.bat`!

---

## 7. Архитектура и вкус фронтенда (FG-Chat)

Если форк тоже будет с веб-интерфейсом, **строго соблюдать** выстраданные с пользователем правила:

- **НЕЛЬЗЯ:** скруглённые ChatGPT-клоны, двойные слэши `//`, капс-телеметрию, кислотный неон, цветные полоски по краям карточек, открытые по умолчанию сайдбары (эффект After Effects), дефолтные шрифты (`Inter`, `IBM Plex`, `JetBrains Mono`, `Unbounded`).
- **НУЖНО:**
  - Чистый, тихий, острый (`border-radius: 0px`) **Swiss-editorial / Braun / Leica минимализм** на тёплом матовом графите (`#111110`, `#171715`), тёплый белый текст (`#EAE7E1`), тончайшие границы `rgba(255,255,255,0.08)`, максимум один сдержанный акцент (`#E04F26`).
  - По умолчанию обе шторки (`Чаты` и `Память / Настройки`) **закрыты**, открываются поверх с **полным затемнением всего экрана** (backdrop `z-30`, шторки `z-40` выше композера `z-10`).
  - Отлично сработавшая типографика: `Geologica` (текст) + `Literata` (заголовки и тихие размышления) + `Martian Mono` (код/цифры).
  - Жирные заголовки в списках: приглушённые архивные/минеральные плашки со смещённым квадратиком сзади, чередующиеся по `:nth-of-type(4n+1..4)` (охра → шалфей → кобальт → терракота).
  - **Критические тех-мелочи, которые мы уже пофиксили (не ломать!):**
    - `ReactMarkdown` `components` держать **константами на уровне модуля** (`STATIC_COMPONENTS` / `STREAMING_COMPONENTS`), иначе при стриминге React перемонтирует абзацы на каждый токен и текст бьётся в конвульсиях! Новые слова выплывают плавно снизу вверх (`translateY(5px) -> 0`, `opacity: 0 -> 1`).
    - KaTeX защитить от Tailwind Preflight: `.katex { line-height: 1.2 !important; } .katex * { box-sizing: content-box !important; } .katex .frac-line { border-bottom-style: solid !important; }`.
    - `Lenis` скролл + мгновенный scroll-yield; кнопка `↓ Вниз / К ответу` привязана строго по центру над композером.
    - Ленивые чаты (пустой черновик не сохраняется на диск до первого сообщения), но шторка `Память / Инструкция` работает и на `0` сообщений через `effectiveSession`.
    - Поддержка: удаление любых сообщений, удаление отдельных `thought`-блоков и очистка всех мыслей, системная инструкция на каждый чат (`system_prompt`), слайдер температуры (`0.00–1.50` шаг `0.05` + пресеты), Per-Chat RAG + Auto-Recap.
    - Однопоточный HTTP-сервер: во время активного SSE-стрима фронтенд не должен слать параллельные polling-запросы к `/api/telemetry` — всю живую телеметрию брать из SSE-событий.
