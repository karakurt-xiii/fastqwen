# FastGemma

Кастомный нативный движок инференса **Gemma 4 26B-A4B (MoE)**, написанный с нуля на **Rust + CUDA 12.4 (`sm_89` Ada Lovelace) + Zen 3 AVX2/FMA C++** специально под связку **AMD Ryzen 5 5500 + NVIDIA RTX 4060 8 GB + 32 GB DDR4-3200** с **нулевой записью на M.2 SSD** и поддержкой **24K+ контекстного окна**.

## Ключевые архитектурные фишки
- **0 байт записи на SSD / 0 свопинга:** Вся модель (`15.64 GB` GGUF) один раз читается последовательно в RAM; при загрузке строки `gate`/`up` экспертов перепаковываются in-place в памяти для линейного стриминга по DDR4 и GDDR6.
- **Q8_0 Гибридный 24K KV-кэш (`361 MB` в VRAM):** 25 SWA-1024 слоёв + 5 Global 24K+ слоёв (unified `K=V`, p-RoPE + `rope_freqs.weight`) со **Split-K FlashDecoding** на Global слоях.
- **Elastic 4.25 GB Hot-Expert VRAM Cache:** Глобальные zero-fragmentation пулы (`Q8_0` + `Q5_0`, `1,131` слот = `29.5%` всех 3,840 экспертов; или `1,332` слота = `34.7%` с `--turbo-q4`), перехватывающие **75%–90%** всех MoE-активаций прямо в GDDR6, плюс фоновый неблокирующий **async PCIe DMA promoter**.
- **Single-Submission Full-Model 30-Layer CUDA Graph + Mapped Doorbell Co-Execution:**
  - Все **~690 ядер** всех 30 слоёв + LM-Head + GPU Argmax захвачены в **один `cudaGraphExec_t`** (`~10 мкс` запуск всей 26B модели!).
  - **0 `cudaStreamSync` и 0 `cudaMemcpyAsync` внутри 30 слоёв**: GPU-роутер через zero-copy `cudaHostAllocMapped` + `__threadfence_system()` будит 6-ядерный pinned Zen 3 spin-pool (`0.48 мкс` барьер), и RTX 4060 считает Shared FFN + горячих экспертов **одновременно** с тем, как Ryzen 5 5500 считает промахнувшихся холодных экспертов на `Q8_K/Q8_0 × vpmaddubsw`.
- **Ada `sm_89` `__dp4a` ядра + слияние операций:** Fused `post_attn_router_prep`, `merge_moe_doorbell`, `ffn_gate_up_geglu`, `gemv_qk_q4k`, **Zero-Syncthreads `int4` 32-split Warp FlashDecoding**, weight-reuse batched GEMM (`B = 2..8`) и экспериментальный **Self-Speculative VRAM-Only Shadow Draft + N-gram Lookup**.

## Реальные замеры на Ryzen 5 5500 + RTX 4060 8GB + 32GB DDR4 (24K контекст, 0 записи на SSD)

| Этап / Режим | Декод (`tok/s`) | Префилл (`tok/s`) | Качество |
|---|---:|---:|---|
| LM Studio (`llama.cpp` baseline) | `9–12` | — | эталон Q4_K_M |
| Фаза 1: Свой базовый движок (0% кэш экспертов) | `13.93` | `19.0` | 100% lossless |
| Фаза 2: Zen 3 AVX2 `Q8_K/Q8_0 × vpmaddubsw` + SMEM GPU GEMV | `18.66` | `40.6` | 100% lossless |
| Фаза 3: Elastic 4.2 GB VRAM Cache + Q8_0 KV + `__dp4a` | `29.97` | `36.2` | 100% lossless |
| Фаза 5: **Full-Model 30-Layer CUDA Graph + Mapped Doorbell + Interleaved DDR4 + `int4` Warp FlashDecoding** | **`50.14`** | **`97.3` пик** | **100% exact native Q4_K_M** |
| **Стресс-тест на 17,467 реальных токенах контекста (24K окно, Needle-in-a-Haystack)** | **`43.58`** | **`88.7` сред.** | **100% точный код `OMEGA-7391-RYZEN4060`** |
| Эксперимент: `vram-only` (чистый RTX 4060 GPU-потолок) | `60.67` | — | деградация формул (только для черновика) |

## Быстрый старт

```powershell
# 1. FG-CHAT (веб-интерфейс FG-01 Telemetry Deck + Per-Chat RAG & Auto-Recap + OpenAI API)
#    После запуска открой в браузере: http://127.0.0.1:8080/
.\target\release\fastgemma.exe serve --port 8080 --ctx 24576 --think

# 2. Интерактивный CLI-чат с живым 24K KV-кэшем (100% lossless Doorbell + CUDA Graph)
.\target\release\fastgemma.exe chat --ctx 24576 --think

# 3. Одиночный прогон с телеметрией (100% lossless native Q4_K_M)
.\target\release\fastgemma.exe run --prompt "Твой промпт" --max-tokens 512 --ctx 24576 --mode doorbell --think

# 4. Стресс-тест 24K контекста (Needle-in-a-Haystack) и железный бенчмарк
.\target\release\fastgemma.exe test-24k --tokens 16384
.\target\release\fastgemma.exe bench-hw
```

## FG-CHAT (`web/`)
Кастомный UI **FG-01 Telemetry Deck** на React + TypeScript + Framer Motion + Lenis:
- **0px Swiss-Industrial стиль** с тактильными квадратными кнопками и кастомными SVG-иконками.
- **Neural Trace Cartridge:** живой осциллограф рассуждений (`<|channel>thought`) с авто-схлопыванием в компактный картридж со штрихкодом.
- **Offset Chromatic Blocks:** автоматическая подсветка жирных заголовков в списках цветными смещёнными квадратами + KaTeX формулы и техно-блоки кода.
- **Active Memory Rack (Per-Chat RAG + Auto-Recap):** автоматическое (по настраиваемому порогу % от 24K) или ручное (`RECAP NOW`) сжатие дальних сообщений в Rolling Recap + атомарные RAG-карточки (`FACT`, `DECISION`, `CODE`, `PREF`, `ENTITY`) с гибридным BM25 RU/EN поиском и живой подсветкой `MATCH %`.
- **Slave-UX:** инерционный скролл Lenis, мгновенный scroll-yield при стриминге, `React.memo` для отсутствия лагов на длинных чатах и мгновенный `ABORT`.

Сборка фронтенда:
```powershell
cd web
npm install
npm run build
```

## Сборка из исходников
Требуется Rust (`cargo`), CUDA 12.4 (`nvcc`) и Visual Studio C++ (`vcvars64.bat`, MSVC 14.44):
```powershell
cargo build --release
```
