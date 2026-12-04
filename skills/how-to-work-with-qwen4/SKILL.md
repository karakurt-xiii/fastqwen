---
name: how-to-work-with-qwen4
description: >-
  Delegate routine coding, boilerplate generation, unit test writing, multi-file refactoring,
  long log/file analysis, and unlimited web documentation lookups to the user's local
  FastQwen server (Qwen 4 35B-A3B, 64K context, ~60 tok/s, zero cloud quota cost). Use this
  proactively whenever breaking down an implementation plan or facing high-volume code/doc
  work to save cloud tokens and speed up execution.
---

# How to Work with Local Qwen 4 (FastQwen)

The user runs a heavily optimized local **Qwen 4 35B-A3B** engine (**FastQwen**, RTX 4060 + Ryzen 5500, **64K context**, **55–62 tok/s**, **0 SSD writes**) with **unlimited Fast/Tor web search & page reading** and strong coding benchmarks (**DeepSWE v1.1: 61.8**, **LiveCodeBench: ~77**, **Terminal-Bench 4.1: 21.2**).

Full reference: [HOWTOWORKWITHQWEN4.md](file:///c:/Users/FoundersPC/Desktop/fastqwen/HOWTOWORKWITHQWEN4.md)
Worker CLI: [qwen4_worker.py](file:///c:/Users/FoundersPC/Desktop/fastqwen/tools/qwen4_worker.py)

## When to Delegate to Qwen 4 vs Keep in Cloud
- **Keep in Cloud (you):** architectural design, decomposing plans, reviewing diffs, debugging subtle multi-file invariants, running builds/tests and final verification.
- **Delegate to Local Qwen 4:**
  - Writing self-contained modules, UI components, adapters, or boilerplate files from your spec.
  - Generating unit/integration test suites.
  - Summarizing or extracting signals from large logs, tracebacks, or 10K–45K files.
  - Looking up fresh library/framework docs online via `--web fast` (or `--web tor`).
  - Iterating sequentially over independent coding tasks in a plan (`batch plan.json`).

## Step 1: Check Health First
```powershell
python c:\Users\FoundersPC\Desktop\fastqwen\tools\qwen4_worker.py health
```
If offline, do not try heavy workarounds silently — either start it only when asked, or tell the user they can start `c:\Users\FoundersPC\Desktop\fastqwen\start.bat`.

## Step 2: Run Single Tasks (`ask`), Research (`research`), or Multi-Step Plans (`batch`)

### Single file / coding task:
```powershell
python c:\Users\FoundersPC\Desktop\fastqwen\tools\qwen4_worker.py ask `
  --effort low --temp 0.4 --top-k 5 --min-p 0.35 `
  --context-files path/to/spec_or_types.ts `
  --system "Output ONLY complete valid code with no explanation or markdown fences." `
  --prompt "Implement ..." `
  --strip-fences --out path/to/output.ts
```

### Unlimited live web search / doc lookup (`--web fast` or `--web tor`):
```powershell
python c:\Users\FoundersPC\Desktop\fastqwen\tools\qwen4_worker.py ask `
  --effort high --web fast --temp 0.6 `
  --prompt "Search latest documentation for <crate/library> and provide exact API signature + working snippet."
```

### Research / large-file reading (saves cloud input tokens):
When a file exceeds ~300 lines or you need to extract signals from docs/logs, offload to Qwen 4 instead of reading it into cloud context:
```powershell
python c:\Users\FoundersPC\Desktop\fastqwen\tools\qwen4_worker.py research `
  --files path/to/large_module.rs path/to/spec.md `
  --prompt "Summarize the public API surface and list all unsafe blocks." `
  --web fast
```
Use `--web fast` to let Qwen 4 also pull live docs while researching. The output is a concise summary you can act on without spending cloud input tokens on the full file.

### Batch plan execution (Maximizes FastQwen KV/GDN Prefix Cache!):
Write a temporary JSON plan (in your scratch dir, NOT polluting the repo) with shared repo context in `shared_system` / `shared_context_files` so Qwen 4 caches the prefix once and runs each step near-instantly:
```powershell
python c:\Users\FoundersPC\Desktop\fastqwen\tools\qwen4_worker.py batch C:\path\to\scratch\qwen_plan.json
```

**Batch task modes:**
- **`mode: "generate"`** (default) — produces a new file via `--out`.
- **`mode: "patch"`** — applies surgical SEARCH/REPLACE edits to an existing file (specify `"file": "path/to/target.rs"`). Ideal for refactors and targeted fixes within a batch.

**Per-task `check` + `retries`:**
Each task may include a `"check"` command (e.g. `"cargo check -p my_crate"`) and `"retries": 3`. If the check fails, Qwen 4 auto-retries the task up to N times, enabling fully autonomous self-fixing batches without manual iteration.

### Auto-fix loop & surgical edits:
- **`--check`** on `ask` runs a compile/lint/test loop after generation, auto-retrying up to N times until the output passes — ideal for self-contained modules where you want a verified result without manual iteration.
- **`patch`** subcommand applies surgical SEARCH/REPLACE blocks to existing files (no full-file rewrite), perfect for targeted fixes, refactors, or integrating small diffs back into the codebase.

## Rules for Cloud Agents
1. **Always verify Qwen 4 outputs:** read/inspect generated files and run the project's compiler/linter/tests (`cargo check`, `tsc`, `pytest`, etc.) — treat Qwen 4 like a fast junior/mid engineer working from your spec.
2. **Keep shared prefix & `effort` stable within a batch:** changing `effort` between tasks changes the first system line (`Reasoning effort is set to ...`) and invalidates the prefix cache.
3. **Never touch user files destructively without reading the diff first.** Use `--out` on new files or temp files, inspect, then integrate cleanly.
4. **Prefer `research` over reading large files into cloud context.** If a file is >300 lines or you only need a summary/extraction, delegate to `research` to save cloud input tokens.
