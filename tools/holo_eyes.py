#!/usr/bin/env python3
"""Fast local vision eyes & GUI grounding client for Hcompany/Holo-3.1-4B
running on local CUDA llama-server (http://127.0.0.1:8081).
"""

from __future__ import annotations

import base64
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HOLO_URL = "http://127.0.0.1:8081/v1/chat/completions"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def image_to_data_url(path_or_data: str) -> str:
    if path_or_data.startswith("data:image/"):
        return path_or_data
    p = Path(path_or_data)
    raw = p.read_bytes()
    ext = p.suffix.lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def call_holo(data_url: str, prompt: str, max_tokens: int = 280) -> tuple[str, int]:
    body = {
        "model": "holo-3.1-4b",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        HOLO_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8", errors="replace"))
    ms = int((time.perf_counter() - t0) * 1000)
    content = ((res.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return content.strip(), ms


def cmd_describe(img_arg: str) -> dict:
    data_url = image_to_data_url(img_arg)
    prompt = (
        "Briefly describe this desktop screenshot in English (max 90 words) for an automation agent.\n"
        "Include: 1) Active app/website & state (loaded/loading/login/captcha), "
        "2) Key visible text, names, addresses, phone numbers, or search results (preserve exact Russian text if shown), "
        "3) Key clickable UI elements (search box, buttons, tabs, links). Factual, terse bullets."
    )
    text, ms = call_holo(data_url, prompt, max_tokens=200)
    return {"ok": True, "description": text, "ms": ms}


def cmd_locate(img_arg: str, target: str) -> dict:
    data_url = image_to_data_url(img_arg)
    prompt = (
        f"Point to the exact center of this UI element on the screenshot: {target}\n"
        "Use normalized coordinates from 0 to 1000 where (0, 0) is top-left and (1000, 1000) is bottom-right.\n"
        "Respond ONLY with JSON: {\"x\": <integer>, \"y\": <integer>}."
    )
    raw, ms = call_holo(data_url, prompt, max_tokens=48)
    found = False
    x, y = 0, 0
    m_obj = re.search(r"\{[^{}]*\}", raw)
    if m_obj:
        try:
            obj = json.loads(m_obj.group(0))
            if "x" in obj and "y" in obj:
                fx = float(obj["x"])
                fy = float(obj["y"])
                if 0 < fx <= 1 and 0 < fy <= 1:
                    fx *= 1000
                    fy *= 1000
                x, y = int(fx), int(fy)
                found = bool(obj.get("found", True)) and (x > 0 or y > 0)
                return {"ok": True, "found": found, "x": max(0, min(1000, x)), "y": max(0, min(1000, y)), "ms": ms, "raw": raw}
        except Exception:
            pass
    nums = re.findall(r"\d+(?:\.\d+)?", raw)
    if len(nums) >= 2:
        fx, fy = float(nums[0]), float(nums[1])
        if 0 < fx <= 1 and 0 < fy <= 1:
            fx *= 1000
            fy *= 1000
        if 0 <= fx <= 1000 and 0 <= fy <= 1000 and (fx > 0 or fy > 0):
            x, y, found = int(fx), int(fy), True
    return {"ok": True, "found": found, "x": max(0, min(1000, x)), "y": max(0, min(1000, y)), "ms": ms, "raw": raw}


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(json.dumps({"ok": False, "error": "Usage: holo_eyes.py <describe|locate> <img_path> [target]"}))
        sys.exit(2)
    cmd = sys.argv[1]
    if cmd == "describe":
        print(json.dumps(cmd_describe(sys.argv[2]), ensure_ascii=False))
    elif cmd == "locate" and len(sys.argv) >= 4:
        print(json.dumps(cmd_locate(sys.argv[2], sys.argv[3]), ensure_ascii=False))
    else:
        print(json.dumps({"ok": False, "error": f"Unknown command: {cmd}"}))
        sys.exit(2)
