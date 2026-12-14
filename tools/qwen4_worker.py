#!/usr/bin/env python3
"""Lightweight zero-dependency CLI worker for delegating coding, tests, log analysis,
and web-grounded research tasks from Antigravity to the local FastQwen server.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


SURGICAL_SYSTEM = (
    "You are a surgical code editor. Output ONLY one or more SEARCH/REPLACE blocks in this exact format:\n"
    "<<<SEARCH\nexact existing lines\n===\nreplacement lines\n>>>REPLACE\n"
    "No prose, no markdown fences outside blocks."
)


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 300) -> dict[str, Any]:
    """Perform a GET or POST JSON request using stdlib urllib."""
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json; charset=utf-8"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def strip_outer_fences(text: str) -> str:
    """Remove an outer Markdown ```lang ... ``` wrapper (even if truncated before closing fence)."""
    s = text.strip()
    m = re.match(r"^```[a-zA-Z0-9_+\-.]*\s*\r?\n(.*?)\r?\n```\s*$", s, flags=re.DOTALL)
    if m:
        return m.group(1) + "\n"
    m_open = re.match(r"^```[a-zA-Z0-9_+\-.]*\s*\r?\n(.*)$", s, flags=re.DOTALL)
    if m_open:
        return m_open.group(1)
    return text


def run_check_cmd(cmd: str) -> tuple[bool, str]:
    """Run a verification command (e.g. cargo test / pytest) and return (ok, combined_output)."""
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode == 0, out.strip()


def apply_search_replace_blocks(original: str, model_output: str) -> tuple[str, int]:
    """Apply <<<SEARCH ... === ... >>>REPLACE blocks to `original`."""
    pattern = re.compile(r"<<<SEARCH\r?\n(.*?)\r?\n===\r?\n(.*?)\r?\n>>>REPLACE", flags=re.DOTALL)
    blocks = pattern.findall(model_output)
    updated = original
    applied = 0
    for target, repl in blocks:
        if target in updated:
            updated = updated.replace(target, repl, 1)
            applied += 1
    return updated, applied


def sanitize_special_tokens(text: str) -> str:
    """Prevent literal Qwen4 control tags inside context files from triggering thinking/turn splits."""
    return (
        text.replace("<think>", "<THINK_TAG>")
        .replace("</think>", "</THINK_TAG>")
        .replace("<|im_start|>", "<IM_START>")
        .replace("<|im_end|>", "<IM_END>")
    )


def build_context_block(files: list[str]) -> str:
    """Read context files cleanly into stable Markdown sections for KV/GDN prefix caching."""
    parts: list[str] = []
    for raw_path in files:
        p = Path(raw_path)
        if not p.exists():
            parts.append(f"### File: {raw_path}\n[NOT FOUND]")
            continue
        content = sanitize_special_tokens(p.read_text(encoding="utf-8", errors="replace"))
        parts.append(f"### File: {raw_path}\n```\n{content}\n```")
    return "\n\n".join(parts)


def run_completion(
    base_url: str,
    system_text: str,
    prompt: str,
    effort: str,
    web_mode: str,
    temperature: float,
    top_k: int,
    min_p: float,
    max_tokens: int,
) -> tuple[str, str, float]:
    """Call /v1/chat/completions on local FastQwen and return (content, reasoning, elapsed_s)."""
    messages: list[dict[str, str]] = []
    if system_text.strip():
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": prompt})

    body = {
        "model": "qwen4-35b-a3b-fastqwen",
        "messages": messages,
        "reasoning_effort": effort,
        "web_mode": web_mode,
        "temperature": temperature,
        "top_k": top_k,
        "min_p": min_p,
        "max_tokens": max_tokens,
        "stream": False,
    }
    t0 = time.perf_counter()
    res = http_json(f"{base_url}/v1/chat/completions", body, timeout=240)
    dt = time.perf_counter() - t0
    choice = (res.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return msg.get("content") or "", msg.get("reasoning_content") or "", dt


def cmd_health(base_url: str) -> int:
    try:
        tel = http_json(f"{base_url}/api/telemetry", timeout=5)
        web = http_json(f"{base_url}/api/web/status", timeout=5)
    except Exception as exc:
        print(f"FASTQWEN OFFLINE at {base_url}: {exc}")
        print("Start server first with: .\\target\\release\\fastqwen.exe serve --port 8080 --ctx 65536 --think --mtp --draft-k 1")
        return 1

    print(
        f"FASTQWEN READY | {tel.get('model')} | ctx={tel.get('max_ctx')} | "
        f"VRAM_free={tel.get('vram_free_mb')} MiB | cache_hit={tel.get('vram_hit_pct', 0):.1f}% | "
        f"mtp={tel.get('mtp_enabled')} ({tel.get('mtp_accept_pct', 0):.1f}%) | "
        f"tor={web.get('tor_available')} ({web.get('tor_proxy')})"
    )
    return 0


def cmd_ask(base_url: str, args: argparse.Namespace) -> int:
    prompt = args.prompt or ""
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8", errors="replace")
    if not prompt.strip():
        print("Error: --prompt or --prompt-file is required", file=sys.stderr)
        return 2

    sys_parts: list[str] = []
    if args.system_file:
        sys_parts.append(Path(args.system_file).read_text(encoding="utf-8", errors="replace"))
    if args.system:
        sys_parts.append(args.system)
    if args.context_files:
        sys_parts.append(build_context_block(args.context_files))
    system_text = "\n\n".join(p for p in sys_parts if p.strip())

    content, reasoning, dt = run_completion(
        base_url=base_url,
        system_text=system_text,
        prompt=prompt,
        effort=args.effort,
        web_mode=args.web,
        temperature=args.temp,
        top_k=args.top_k,
        min_p=args.min_p,
        max_tokens=args.max_tokens,
    )

    out_text = strip_outer_fences(content) if args.strip_fences else content
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_text, encoding="utf-8")
        print(f"[OK] Wrote {len(out_text)} chars to {args.out} in {dt:.2f}s (effort={args.effort}, web={args.web})")

        if args.check:
            for attempt in range(args.retries + 1):
                ok, check_out = run_check_cmd(args.check)
                if ok:
                    print(f"[CHECK PASS] {args.check}")
                    return 0
                print(f"[CHECK FAIL attempt {attempt + 1}/{args.retries + 1}] {args.check}", file=sys.stderr)
                if attempt >= args.retries:
                    print(check_out[-2500:], file=sys.stderr)
                    return 1
                fix_prompt = (
                    f"The previous output written to `{args.out}` failed verification command `{args.check}`.\n"
                    f"Error output:\n```\n{check_out[-3500:]}\n```\n\n"
                    f"Current file `{args.out}`:\n```\n{out_text}\n```\n\n"
                    "Return the COMPLETE fixed file only, no prose."
                )
                content, _, dt_fix = run_completion(
                    base_url=base_url,
                    system_text=system_text,
                    prompt=fix_prompt,
                    effort=args.effort,
                    web_mode=args.web,
                    temperature=min(args.temp, 0.3),
                    top_k=args.top_k,
                    min_p=args.min_p,
                    max_tokens=args.max_tokens,
                )
                out_text = strip_outer_fences(content) if args.strip_fences else content
                out_path.write_text(out_text, encoding="utf-8")
                print(f"[AUTO-FIX {attempt + 1}] Rewrote {args.out} ({len(out_text)} chars) in {dt_fix:.2f}s")
    else:
        if args.show_thinking and reasoning:
            print("=== THINKING ===")
            print(reasoning)
            print("=== ANSWER ===")
        print(out_text)
        print(f"\n--- FastQwen: {dt:.2f}s | effort={args.effort} | web={args.web} | chars={len(out_text)} ---", file=sys.stderr)
    return 0


def cmd_patch(base_url: str, args: argparse.Namespace) -> int:
    target_path = Path(args.file)
    if not target_path.exists():
        print(f"Error: file not found: {args.file}", file=sys.stderr)
        return 2
    original = target_path.read_text(encoding="utf-8", errors="replace")
    sys_text = SURGICAL_SYSTEM
    prompt = f"### File: {args.file}\n```\n{original}\n```\n\nTask: {args.prompt}"
    content, _, dt = run_completion(
        base_url=base_url,
        system_text=sys_text,
        prompt=prompt,
        effort=args.effort,
        web_mode=args.web,
        temperature=args.temp,
        top_k=args.top_k,
        min_p=args.min_p,
        max_tokens=args.max_tokens,
    )
    updated, applied = apply_search_replace_blocks(original, content)
    if applied == 0:
        print(f"[PATCH FAIL] 0 SEARCH/REPLACE blocks matched in {args.file} ({dt:.2f}s)", file=sys.stderr)
        return 1
    target_path.write_text(updated, encoding="utf-8")
    print(f"[PATCH OK] Applied {applied} block(s) to {args.file} in {dt:.2f}s")
    if args.check:
        ok, check_out = run_check_cmd(args.check)
        if not ok:
            print(f"[CHECK FAIL] {args.check}\n{check_out[-2500:]}", file=sys.stderr)
            return 1
        print(f"[CHECK PASS] {args.check}")
    return 0


def cmd_research(base_url: str, args: argparse.Namespace) -> int:
    """Feed files as system context and ask Qwen 4 for a dense technical summary."""
    sys_parts: list[str] = []
    if args.files:
        sys_parts.append(
            "You are Qwen 4, a research analyst supporting an orchestrator coding agent. "
            "Return a compact, high-density technical summary: exact file paths, key symbols "
            "(functions, types, constants), behavior notes with line references, and data/control "
            "flow between them. Terse bullets only - no preamble, no filler, no restating the prompt."
        )
        sys_parts.append(build_context_block([str(f) for f in args.files]))

    content, reasoning, dt = run_completion(
        base_url=base_url,
        system_text="\n\n".join(p for p in sys_parts if p.strip()),
        prompt=args.prompt,
        effort=args.effort,
        web_mode=args.web,
        temperature=0.3,
        top_k=5,
        min_p=0.35,
        max_tokens=args.max_tokens,
    )

    if args.show_thinking and reasoning:
        print("=== THINKING ===")
        print(reasoning)
        print("=== ANSWER ===")
    print(content)
    print(
        f"\n--- FastQwen research: {dt:.2f}s | effort={args.effort} | web={args.web} | "
        f"chars={len(content)} ---",
        file=sys.stderr,
    )
    return 0


def cmd_batch(base_url: str, plan_path: str) -> int:
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    shared_parts: list[str] = []
    if plan.get("shared_system"):
        shared_parts.append(str(plan["shared_system"]))
    if plan.get("shared_context_files"):
        shared_parts.append(build_context_block([str(p) for p in plan["shared_context_files"]]))
    shared_system = "\n\n".join(p for p in shared_parts if p.strip())

    defaults = dict(plan.get("defaults") or {})
    for k in ("effort", "web", "temp", "top_k", "min_p", "max_tokens", "mode", "strip_fences"):
        if k in plan and k not in defaults:
            defaults[k] = plan[k]
    tasks = plan.get("tasks") or []
    print(f"Running {len(tasks)} FastQwen tasks (shared prefix chars={len(shared_system)})...", flush=True)

    for i, task in enumerate(tasks, start=1):
        tid = task.get("id") or task.get("name") or f"task-{i}"
        effort = str(task.get("effort", defaults.get("effort", "off")))
        web_mode = str(task.get("web", defaults.get("web", "off")))
        temp = float(task.get("temp", defaults.get("temp", 0.25)))
        top_k = int(task.get("top_k", defaults.get("top_k", 20)))
        min_p = float(task.get("min_p", defaults.get("min_p", 0.05)))
        max_tokens = int(task.get("max_tokens", defaults.get("max_tokens", 4096)))
        mode = str(task.get("mode", defaults.get("mode", "generate")))
        check_cmd = str(task.get("check", defaults.get("check", "")))
        retries = int(task.get("retries", defaults.get("retries", 2)))

        prompt = str(task.get("prompt", ""))
        extra_files = task.get("extra_files") or task.get("context_files") or []
        if extra_files:
            prompt = f"{build_context_block([str(p) for p in extra_files])}\n\n{prompt}"

        target: Path | None = None
        out_text = ""

        if mode == "patch":
            target = Path(str(task.get("file") or task.get("target") or ""))
            if not target.exists():
                print(f"[{i}/{len(tasks)}] {tid}: [PATCH SKIP] file not found: {target}", file=sys.stderr, flush=True)
                continue
            original = target.read_text(encoding="utf-8", errors="replace")
            content, _reasoning, dt = run_completion(
                base_url=base_url,
                system_text=SURGICAL_SYSTEM,
                prompt=f"### File: {target}\n```\n{sanitize_special_tokens(original)}\n```\n\nTask: {prompt}",
                effort=effort,
                web_mode=web_mode,
                temperature=temp,
                top_k=top_k,
                min_p=min_p,
                max_tokens=max_tokens,
            )
            updated, applied = apply_search_replace_blocks(original, content)
            if applied == 0:
                print(
                    f"[{i}/{len(tasks)}] {tid}: [PATCH FAIL] 0 SEARCH/REPLACE blocks matched in {target} ({dt:.2f}s)",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            target.write_text(updated, encoding="utf-8")
            out_text = updated
            print(f"[{i}/{len(tasks)}] {tid}: [PATCH OK] applied {applied} block(s) to {target} in {dt:.2f}s", flush=True)
        else:
            content, _reasoning, dt = run_completion(
                base_url=base_url,
                system_text=shared_system,
                prompt=prompt,
                effort=effort,
                web_mode=web_mode,
                temperature=temp,
                top_k=top_k,
                min_p=min_p,
                max_tokens=max_tokens,
            )
            out_text = strip_outer_fences(content) if task.get("strip_fences", defaults.get("strip_fences", True)) else content
            out_file = task.get("out") or task.get("output")
            if out_file:
                out_path = Path(out_file)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(out_text, encoding="utf-8")
                extra_info = f", reasoning={len(_reasoning)}c" if _reasoning else ""
                print(f"[{i}/{len(tasks)}] {tid}: wrote {out_path} ({len(out_text)} chars{extra_info}) in {dt:.2f}s", flush=True)
            else:
                print(f"\n=== [{i}/{len(tasks)}] {tid} ({dt:.2f}s) ===\n{out_text}", flush=True)

        if check_cmd:
            for attempt in range(retries + 1):
                ok, check_out = run_check_cmd(check_cmd)
                if ok:
                    print(f"[{i}/{len(tasks)}] {tid}: [CHECK PASS] {check_cmd}")
                    break
                if attempt >= retries:
                    print(
                        f"[{i}/{len(tasks)}] {tid}: [CHECK FAIL] {check_cmd}\n{check_out[-2500:]}",
                        file=sys.stderr,
                    )
                    break
                fix_prompt = (
                    f"Verification command `{check_cmd}` failed after the last edit.\n"
                    f"Error output:\n```\n{check_out[-3500:]}\n```\n\n"
                    f"Current file `{target if target else task.get('out', '')}`:\n```\n{out_text}\n```\n\n"
                    + (
                        "Return ONLY the SEARCH/REPLACE blocks that fix it."
                        if mode == "patch"
                        else "Return the COMPLETE fixed file only, no prose."
                    )
                )
                content, _, dt_fix = run_completion(
                    base_url=base_url,
                    system_text=SURGICAL_SYSTEM if mode == "patch" else shared_system,
                    prompt=fix_prompt,
                    effort=effort,
                    web_mode=web_mode,
                    temperature=min(temp, 0.3),
                    top_k=top_k,
                    min_p=min_p,
                    max_tokens=max_tokens,
                )
                if mode == "patch" and target is not None:
                    updated, applied = apply_search_replace_blocks(target.read_text(encoding="utf-8", errors="replace"), content)
                    if applied:
                        target.write_text(updated, encoding="utf-8")
                        out_text = updated
                        print(f"[{i}/{len(tasks)}] {tid}: [AUTO-FIX {attempt + 1}] re-patched {target} in {dt_fix:.2f}s")
                    else:
                        print(f"[{i}/{len(tasks)}] {tid}: [AUTO-FIX {attempt + 1}] 0 blocks matched", file=sys.stderr)
                else:
                    out_text = strip_outer_fences(content) if task.get("strip_fences", defaults.get("strip_fences", False)) else content
                    if task.get("out"):
                        Path(task["out"]).write_text(out_text, encoding="utf-8")
                    print(f"[{i}/{len(tasks)}] {tid}: [AUTO-FIX {attempt + 1}] rewrote output ({len(out_text)} chars) in {dt_fix:.2f}s")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Antigravity -> Local FastQwen 4 35B-A3B Worker CLI")
    parser.add_argument("--host", default=os.environ.get("FASTQWEN_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FASTQWEN_PORT", "8080")))

    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health", help="Check FastQwen telemetry & Tor status")

    p_ask = sub.add_parser("ask", help="Run a single task on local FastQwen")
    p_ask.add_argument("--prompt", default="")
    p_ask.add_argument("--prompt-file", default="")
    p_ask.add_argument("--system", default="")
    p_ask.add_argument("--system-file", default="")
    p_ask.add_argument("--context-files", nargs="*", default=[])
    p_ask.add_argument("--effort", choices=["off", "low", "high", "xhigh"], default="low")
    p_ask.add_argument("--web", choices=["off", "fast", "tor"], default="off")
    p_ask.add_argument("--temp", type=float, default=0.4)
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--min-p", type=float, default=0.35)
    p_ask.add_argument("--max-tokens", type=int, default=8192)
    p_ask.add_argument("--out", default="")
    p_ask.add_argument("--strip-fences", action="store_true")
    p_ask.add_argument("--show-thinking", action="store_true")
    p_ask.add_argument("--check", default="", help="Shell command to verify --out; auto-retries on failure")
    p_ask.add_argument("--retries", type=int, default=2, help="Max auto-fix retries for --check (default: 2)")

    p_patch = sub.add_parser("patch", help="Apply surgical SEARCH/REPLACE edits to an existing file")
    p_patch.add_argument("--file", required=True, help="Target file to patch")
    p_patch.add_argument("--prompt", required=True, help="Edit instruction")
    p_patch.add_argument("--effort", choices=["off", "low", "high", "xhigh"], default="low")
    p_patch.add_argument("--web", choices=["off", "fast", "tor"], default="off")
    p_patch.add_argument("--temp", type=float, default=0.2)
    p_patch.add_argument("--top-k", type=int, default=5)
    p_patch.add_argument("--min-p", type=float, default=0.35)
    p_patch.add_argument("--max-tokens", type=int, default=4096)
    p_patch.add_argument("--check", default="", help="Optional shell command to verify after patching")

    p_batch = sub.add_parser("batch", help="Execute a JSON plan of sequential tasks sharing a KV prefix")
    p_batch.add_argument("plan_json", help="Path to plan JSON file")

    p_research = sub.add_parser("research", help="Summarize files into a dense technical brief for the orchestrator")
    p_research.add_argument("--files", nargs="*", default=[], help="Files to feed as system context")
    p_research.add_argument("--prompt", required=True, help="Research question")
    p_research.add_argument("--web", choices=["off", "fast", "tor"], default="off")
    p_research.add_argument("--effort", choices=["off", "low", "high", "xhigh"], default="low")
    p_research.add_argument("--max-tokens", type=int, default=2048)
    p_research.add_argument("--show-thinking", action="store_true")

    args = parser.parse_args()
    base_url = f"http://{args.host}:{args.port}"

    if args.cmd == "health":
        return cmd_health(base_url)
    if args.cmd == "ask":
        return cmd_ask(base_url, args)
    if args.cmd == "patch":
        return cmd_patch(base_url, args)
    if args.cmd == "batch":
        return cmd_batch(base_url, args.plan_json)
    if args.cmd == "research":
        return cmd_research(base_url, args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
