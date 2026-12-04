# FastQwen

Local inference engine for **Qwen 4 35B-A3B** (Mixture-of-Experts, 35B total / 3B active parameters) written in **Rust** with **CUDA** GPU acceleration and **AVX2** CPU fallback. Runs the full model on a single 8 GB VRAM consumer GPU by offloading inactive MoE experts to system RAM — no cloud API, no per-token billing, no data leaves the machine.

---

## Key Features

### 64K Context on 8 GB VRAM
The engine splits the model across GPU and CPU: attention layers and active experts stay in VRAM, while the remaining MoE experts are memory-mapped from RAM. This gives you the full **65 536-token (64K) context window** on a single consumer GPU without quantisation tricks or context truncation.

### 55–70 tok/s Decode with Native MTP + Prompt Lookup Decoding
Two speculative decoding techniques are built in:

- **Native MTP (Multi-Token Prediction, K=1):** the model's own multi-head prediction layer generates a draft token that the main forward pass verifies in a single step.
- **Prompt Lookup Decoding:** during multi-turn conversations the engine reuses n-gram patterns from the prompt cache to propose likely continuations, skipping redundant forward passes.

Combined throughput: **55–70 tok/s** on an 8 GB GPU. Batch prefill reaches **108 tok/s** at batch size 32.

### 0 Bytes SSD Writes During Decode
The KV cache and GDN (Grouped Dense Network) state live entirely in RAM and VRAM. After the initial model load, the decode loop performs **zero disk I/O** — no swap thrashing, no SSD wear, no mmap page faults on hot paths.

### Unlimited Web & Tor Search (Zero API Keys)
The built-in search engine provides two tools the model can call natively via OpenAI-compatible tool calling:

- **`web_search`** — queries Brave → DuckDuckGo → Bing → Wikipedia in sequence, no API key required, no rate-limit quota.
- **`fetch_url`** — retrieves any URL, strips HTML to clean Markdown (up to 14K characters), and feeds it back into the context window.
- **Tor mode** (`--web tor`) — routes all requests through a local SOCKS5 proxy (`127.0.0.1:9050`/`9150`) for anonymous browsing.

### Karpathy-Style LLM Wiki
A curated knowledge base lives in `fq_wiki/*.md` — concise, high-density reference documents covering Rust internals, CUDA kernels, transformer architecture, MoE routing, and prompt engineering. The wiki is indexed at startup and available to the model as retrieval context, giving it deep domain knowledge without bloating the prompt.

### Mobile-Ready FQ-Chat Web UI
A lightweight single-page web application served directly by the engine. Features:

- **Per-chat settings** — adjust temperature, top-k, min-p, reasoning effort, and web mode independently for each conversation.
- **Responsive layout** — works on desktop and mobile browsers; the LAN URL is printed on startup so you can open it on your phone immediately.
- **Streaming output** — tokens render as they arrive via Server-Sent Events.

### Antigravity Agent Worker CLI
`tools/qwen4_worker.py` exposes the local engine to cloud AI agents (Antigravity, Claude Code, Codex, etc.) as a programmable worker:

- **`ask`** — single-shot code generation, refactoring, or web search with full parameter control.
- **`batch`** — execute a multi-step plan from a JSON file with shared KV-cache prefix reuse (subsequent steps start in ~0.1–0.3 s).
- **`health`** — check server status.

The companion skill file `skills/how-to-work-with-qwen4/SKILL.md` teaches any Antigravity-compatible agent how to delegate routine coding tasks to the local model, saving **50–70% of cloud quota**.

---

## Quick Start

### Prerequisites

- **Rust** toolchain (stable, 1.77+)
- **CUDA Toolkit** 12.x (for GPU acceleration; falls back to AVX2 CPU if absent)
- **Node.js** 18+ and **npm** (for building the web UI)
- **Python** 3.10+ (for the agent worker CLI)

### 1. Build the Frontend

```bash
cd web
npm install
npm run build
```

This compiles the FQ-Chat single-page app into `web/dist/`, which the Rust binary serves statically.

### 2. Build the Backend

```bash
cargo build --release
```

The resulting binary is at `target/release/fastqwen.exe` (Windows) or `target/release/fastqwen` (Linux/macOS).

### 3. Run

**Windows** — double-click `start.bat` or run it from a terminal:

```bat
start.bat
```

**Any platform** — invoke the binary directly:

```bash
target/release/fastqwen serve --port 8080 --ctx 65536 --think --mtp --draft-k 1
```

| Flag | Description |
| :--- | :--- |
| `--port` | HTTP port (default `8080`) |
| `--ctx` | Context window size in tokens (default `65536`) |
| `--think` | Enable chain-of-thought reasoning output |
| `--mtp` | Enable Native Multi-Token Prediction speculative decoding |
| `--draft-k` | Number of draft tokens per MTP step (default `1`) |

Once the server is ready, open **http://127.0.0.1:8080/** in your browser. The LAN URL is printed to stdout for mobile access.

---

## Project Layout

```
fastqwen/
├── src/                    # Rust source code
│   ├── main.rs             # CLI entry point (serve, ask, health)
│   ├── engine/             # Inference engine core
│   │   ├── model.rs        # Qwen 4 35B-A3B model loader & forward pass
│   │   ├── moe.rs          # Mixture-of-Experts routing & CPU offload
│   │   ├── cuda.rs         # CUDA kernel bindings (cuBLAS, custom ops)
│   │   ├── kv_cache.rs     # In-memory KV cache management
│   │   ├── mtp.rs          # Native Multi-Token Prediction logic
│   │   └── prompt_lookup.rs# Prompt Lookup Decoding
│   ├── server/             # HTTP server (axum)
│   │   ├── api.rs          # OpenAI-compatible /v1/chat/completions
│   │   ├── static_files.rs # Serve web/dist/
│   │   └── sse.rs          # Server-Sent Events streaming
│   ├── search/             # Built-in web search engine
│   │   ├── web_search.rs   # Brave → DDG → Bing → Wikipedia
│   │   ├── fetch_url.rs    # HTML → Markdown converter
│   │   └── tor.rs          # SOCKS5 proxy client
│   └── wiki/               # LLM Wiki indexer & retriever
├── web/                    # FQ-Chat frontend (TypeScript + Vite)
│   ├── src/
│   ├── dist/               # Build output (served by Rust binary)
│   ├── package.json
│   └── vite.config.ts
├── tools/
│   └── qwen4_worker.py     # Antigravity agent worker CLI
├── skills/
│   └── how-to-work-with-qwen4/
│       └── SKILL.md        # Agent skill definition
├── fq_wiki/                # Karpathy-style LLM Wiki (Markdown)
│   ├── rust-internals.md
│   ├── cuda-kernels.md
│   ├── transformer-arch.md
│   └── ...
├── start.bat               # Windows one-click launcher
├── Cargo.toml
└── README.md
```

---

## Installing the Antigravity Skill on a New PC

To let a cloud AI agent (e.g., Antigravity, Claude Code) delegate work to your local Qwen 4 instance:

### 1. Copy the Skill File

Copy the skill directory to your agent's skill search path:

```bash
# Example: Antigravity on a new machine
mkdir -p ~/.antigravity/skills/how-to-work-with-qwen4
cp skills/how-to-work-with-qwen4/SKILL.md ~/.antigravity/skills/how-to-work-with-qwen4/
```

### 2. Copy the Worker CLI

```bash
mkdir -p ~/fastqwen/tools
cp tools/qwen4_worker.py ~/fastqwen/tools/
```

### 3. Configure the Worker Path

The skill file references `qwen4_worker.py` by absolute path. On the new PC, update the path inside `SKILL.md` (or set the environment variable):

```bash
export QWEN4_WORKER_PATH=~/fastqwen/tools