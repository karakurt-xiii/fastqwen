#!/usr/bin/env python3
"""
Download CPU-only llama-server.exe (Windows x64) and local translation GGUF model
into ./translator/ (0 MB VRAM, zero API limits).

Models:
  - translategemma (default): mradermacher/translategemma-4b-it-GGUF (Q4_K_M, ~2.5 GB)
  - hy-mt (fast fallback):    tencent/HY-MT1.5-1.8B-GGUF (Q4_K_M, ~1.1 GB)
"""
import argparse
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRANS_DIR = ROOT / "translator"
MODELS_DIR = TRANS_DIR / "models"

MODELS = {
    "translategemma": {
        "repo": "mradermacher/translategemma-4b-it-GGUF",
        "filename": "translategemma-4b-it.Q4_K_M.gguf",
    },
    "hy-mt": {
        "repo": "tencent/HY-MT1.5-1.8B-GGUF",
        "filename": "HY-MT1.5-1.8B-Q4_K_M.gguf",
    },
}


def download_file(url: str, dst: Path, desc: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "FastQwen/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_pct = -1
        with open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = int(done * 100 / total)
                    if pct >= last_pct + 5 or pct == 100:
                        mb_done = done / (1024 * 1024)
                        mb_tot = total / (1024 * 1024)
                        print(f"  [{desc}] {pct:3d}% ({mb_done:.1f} / {mb_tot:.1f} MB)", flush=True)
                        last_pct = pct
    tmp.replace(dst)


def ensure_llama_server() -> Path:
    exe = TRANS_DIR / "llama-server.exe"
    if exe.exists() and exe.stat().st_size > 1_000_000:
        print(f"[ok] llama-server.exe already present: {exe}")
        return exe

    print("[1/2] Fetching latest ggml-org/llama.cpp Windows CPU x64 release...")
    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
    req = urllib.request.Request(api_url, headers={"User-Agent": "FastQwen/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    chosen = None
    for rel in releases:
        assets = rel.get("assets", [])
        for pattern in ("bin-win-cpu-x64.zip", "bin-win-avx2-x64.zip"):
            for a in assets:
                if a["name"].endswith(pattern):
                    chosen = a
                    break
            if chosen:
                break
        if chosen:
            break

    if not chosen:
        raise RuntimeError("Could not find Windows CPU zip in recent llama.cpp releases.")

    zip_path = TRANS_DIR / chosen["name"]
    print(f"  Downloading {chosen['name']}...")
    download_file(chosen["browser_download_url"], zip_path, "llama.cpp")

    print("  Extracting llama-server.exe and required DLLs...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            base = os.path.basename(member)
            if not base:
                continue
            if base.lower() == "llama-server.exe" or base.lower().endswith(".dll"):
                out = TRANS_DIR / base
                with zf.open(member) as src, open(out, "wb") as dst:
                    dst.write(src.read())
    zip_path.unlink(missing_ok=True)
    if not exe.exists():
        raise RuntimeError("llama-server.exe not found inside archive!")
    print(f"[ok] Installed {exe}")
    return exe


def ensure_model(model_key: str) -> Path:
    cfg = MODELS[model_key]
    dst = MODELS_DIR / cfg["filename"]
    if dst.exists() and dst.stat().st_size > 100_000_000:
        print(f"[ok] Model already present: {dst} ({dst.stat().st_size / 1e9:.2f} GB)")
        return dst

    url = f"https://huggingface.co/{cfg['repo']}/resolve/main/{cfg['filename']}"
    print(f"[2/2] Downloading {cfg['repo']} / {cfg['filename']}...")
    download_file(url, dst, model_key)
    print(f"[ok] Saved {dst}")
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS.keys()), default="translategemma")
    args = ap.parse_args()
    ensure_llama_server()
    ensure_model(args.model)


if __name__ == "__main__":
    main()
