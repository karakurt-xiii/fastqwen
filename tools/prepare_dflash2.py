#!/usr/bin/env python3
"""Download RadixArk/Qwen4-35B-A3B-Dflash2 and pack into FastQwen FQDF2 binary format:
- 2D linear weights -> GGML Q8_0 (34 bytes per 32 weights, ~284 MB VRAM total)
- 1D norms & base_kernel -> F32 (<0.5 MB VRAM)
- predecessor_codebook / successor_codebook -> BF16 (254 MB CPU RAM, 0 MB VRAM)
"""
from __future__ import annotations

import json
import os
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
OUT_DIR = Path("models/dflash2")
SAFETENSORS_PATH = OUT_DIR / "model.safetensors"
CONFIG_PATH = OUT_DIR / "config.json"
FQDF_PATH = OUT_DIR / "qwen4_dflash2.fqdf"

DTYPE_F32 = 0
DTYPE_BF16 = 1
DTYPE_Q8_0 = 2


def download_file(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 1024:
        print(f"[SKIP] {dst} already exists ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[DL] {url} -> {dst}")
    t0 = time.perf_counter()
    req = urllib.request.Request(url, headers={"User-Agent": "FastQwen/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", "0"))
        done = 0
        last_print = t0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            now = time.perf_counter()
            if now - last_print >= 3.0:
                pct = (100.0 * done / total) if total > 0 else 0.0
                mb_s = (done / 1e6) / max(now - t0, 1e-3)
                print(f"  {done / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%) @ {mb_s:.1f} MB/s", flush=True)
                last_print = now
    os.replace(tmp, dst)
    print(f"[OK] Downloaded {dst.name} in {time.perf_counter() - t0:.1f}s")


def bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def quantize_q8_0(arr_f32: np.ndarray) -> bytes:
    """Exact GGML Q8_0: blocks of 32 floats -> [f16 scale (2B) | 32 x int8 (32B)]."""
    flat = arr_f32.reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1)
    scales = (amax / 127.0).astype(np.float32)
    inv_scales = np.where(scales > 0.0, 1.0 / scales, 0.0)
    q = np.rint(flat * inv_scales[:, None]).clip(-127, 127).astype(np.int8)
    scales_f16 = scales.astype(np.float16).view(np.uint8).reshape(-1, 2)
    packed = np.concatenate([scales_f16, q.view(np.uint8)], axis=1)
    return packed.tobytes()


def convert_to_fqdf() -> None:
    if FQDF_PATH.exists() and FQDF_PATH.stat().st_size > 100_000_000:
        print(f"[SKIP] {FQDF_PATH} already exists ({FQDF_PATH.stat().st_size / 1e6:.1f} MB)")
        return
    t0 = time.perf_counter()
    with open(SAFETENSORS_PATH, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len

        keys = sorted(k for k in hdr.keys() if k != "__metadata__")
        print(f"[CONVERT] Packing {len(keys)} tensors -> {FQDF_PATH} ...")

        vram_bytes = 0
        ram_bytes = 0
        tmp = FQDF_PATH.with_suffix(".fqdf.part")
        with open(tmp, "wb") as out:
            out.write(b"FQDF2\x00\x00\x00")
            out.write(struct.pack("<I", len(keys)))

            for name in keys:
                meta = hdr[name]
                shape = [int(x) for x in meta["shape"]]
                s0, s1 = meta["data_offsets"]
                f.seek(data_base + s0)
                raw = f.read(s1 - s0)

                if "codebook" in name:
                    dtype = DTYPE_BF16
                    payload = raw
                    ram_bytes += len(payload)
                elif len(shape) == 2 and shape[1] % 32 == 0 and name.endswith(".weight"):
                    dtype = DTYPE_Q8_0
                    arr = bf16_bytes_to_f32(raw)
                    payload = quantize_q8_0(arr)
                    vram_bytes += len(payload)
                else:
                    dtype = DTYPE_F32
                    arr = bf16_bytes_to_f32(raw)
                    payload = arr.astype("<f4").tobytes()
                    vram_bytes += len(payload)

                name_b = name.encode("utf-8")
                out.write(struct.pack("<III", len(name_b), dtype, len(shape)))
                out.write(name_b)
                for dim in shape:
                    out.write(struct.pack("<Q", dim))
                out.write(struct.pack("<Q", len(payload)))
                out.write(payload)

        os.replace(tmp, FQDF_PATH)
        print(
            f"[OK] Wrote {FQDF_PATH} ({FQDF_PATH.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s | "
            f"GPU Q8_0+F32={vram_bytes / 1e6:.1f} MB | CPU RAM codebooks={ram_bytes / 1e6:.1f} MB"
        )


def main() -> int:
    download_file(f"https://huggingface.co/{REPO}/resolve/main/config.json", CONFIG_PATH)
    download_file(f"https://huggingface.co/{REPO}/resolve/main/model.safetensors", SAFETENSORS_PATH)
    convert_to_fqdf()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
