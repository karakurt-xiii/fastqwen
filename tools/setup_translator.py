#!/usr/bin/env python3
"""
Download Windows CUDA llama-server.exe + cudart DLLs and Gemma-4-E4B-Uncensored Q4_K_M
into ./translator/ for fast GPU-accelerated VRAM-swapped translation.
"""
import argparse
import json
import os
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRANS_DIR = ROOT / "translator"
MODELS_DIR = TRANS_DIR / "models"

HF_REPO = "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive"


def download_file(url: str, dst: Path, desc: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "FastQwen/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_pct = -1
        with open(tmp, "wb") as f:
            while True:
                chunk = resp.read(2 * 1024 * 1024)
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


def ensure_cuda_llama_server() -> Path:
    exe = TRANS_DIR / "llama-server.exe"
    cuda_marker = TRANS_DIR / "ggml-cuda.dll"
    if exe.exists() and cuda_marker.exists():
        print(f"[ok] CUDA llama-server.exe already present: {exe}")
        return exe

    print("[1/2] Fetching latest ggml-org/llama.cpp Windows CUDA 12.4 x64 release...")
    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
    req = urllib.request.Request(api_url, headers={"User-Agent": "FastQwen/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    bin_asset = None
    cudart_asset = None
    for rel in releases:
        assets = rel.get("assets", [])
        b = next((a for a in assets if a["name"].endswith("bin-win-cuda-12.4-x64.zip") and not a["name"].startswith("cudart")), None)
        c = next((a for a in assets if a["name"].startswith("cudart") and "cuda-12.4-x64.zip" in a["name"]), None)
        if b and c:
            bin_asset = b
            cudart_asset = c
            break

    if not bin_asset:
        raise RuntimeError("Could not find Windows CUDA 12.4 zip in recent llama.cpp releases.")

    for asset, label in ((bin_asset, "llama-cuda"), (cudart_asset, "cudart")):
        zip_path = TRANS_DIR / asset["name"]
        print(f"  Downloading {asset['name']}...")
        download_file(asset["browser_download_url"], zip_path, label)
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

    if not exe.exists() or not cuda_marker.exists():
        raise RuntimeError("Failed to extract llama-server.exe + ggml-cuda.dll")
    print(f"[ok] Installed CUDA {exe}")
    return exe


def ensure_gemma4_model() -> Path:
    print(f"[2/2] Checking {HF_REPO} for Q4_K_M GGUF...")
    api_url = f"https://huggingface.co/api/models/{HF_REPO}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "FastQwen/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        info = json.loads(resp.read().decode("utf-8"))

    siblings = [s["rfilename"] for s in info.get("siblings", [])]
    chosen = next((f for f in siblings if f.endswith(".gguf") and "Q4_K_M" in f and "mmproj" not in f.lower()), None)
    if not chosen:
        raise RuntimeError(f"Q4_K_M GGUF not found in {HF_REPO}. Files: {siblings[:10]}")

    dst = MODELS_DIR / os.path.basename(chosen)
    if dst.exists() and dst.stat().st_size > 1_000_000_000:
        print(f"[ok] Model already present: {dst} ({dst.stat().st_size / 1e9:.2f} GB)")
        return dst

    url = f"https://huggingface.co/{HF_REPO}/resolve/main/{chosen}"
    print(f"  Downloading {chosen}...")
    download_file(url, dst, "gemma4-e4b")
    print(f"[ok] Saved {dst}")
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    ensure_cuda_llama_server()
    ensure_gemma4_model()


if __name__ == "__main__":
    main()
