"""
Native Qwen4-35B-A3B Vision Encoder (Qwen3-VL / Qwen4-VL 27-layer ViT + 2x2 Merger).
Reads `mmproj-Qwen4-35B-A3B-F16.gguf` directly and runs on PyTorch CUDA (FP16 Tensor Cores),
writing `[n_vis, 2048]` float32 visual embeddings to the output `.vis` binary file:
  Header: uint32 n_vis, uint32 dim (2048)
  Body:   n_vis * 2048 float32 (little-endian)
"""
import math
import os
import struct
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def load_gguf_tensors(path: str):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rval(t):
            if t == 0: return struct.unpack("<B", f.read(1))[0]
            if t == 1: return struct.unpack("<b", f.read(1))[0]
            if t == 2: return struct.unpack("<H", f.read(2))[0]
            if t == 3: return struct.unpack("<h", f.read(2))[0]
            if t == 4: return struct.unpack("<I", f.read(4))[0]
            if t == 5: return struct.unpack("<i", f.read(4))[0]
            if t == 6: return struct.unpack("<f", f.read(4))[0]
            if t == 7: return struct.unpack("<?", f.read(1))[0]
            if t == 8: return rstr()
            if t == 9:
                et, ln = struct.unpack("<IQ", f.read(12))
                return [rval(et) for _ in range(ln)]
            if t == 10: return struct.unpack("<Q", f.read(8))[0]
            if t == 11: return struct.unpack("<q", f.read(8))[0]
            if t == 12: return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"Unknown GGUF type {t}")

        kv = {}
        for _ in range(n_kv):
            k = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            kv[k] = rval(t)

        infos = []
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, tt, off))

        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_offset = (pos + align - 1) // align * align

        tensors = {}
        for name, dims, tt, off in infos:
            numel = 1
            for d in dims:
                numel *= d
            # GGUF dims are reversed relative to PyTorch row-major shape
            shape = tuple(reversed(dims))
            f.seek(data_offset + off)
            if tt == 0:  # F32
                arr = np.frombuffer(f.read(numel * 4), dtype=np.float32).copy()
            elif tt == 1:  # F16
                arr = np.frombuffer(f.read(numel * 2), dtype=np.float16).copy()
            else:
                raise ValueError(f"Unsupported tensor type {tt} for {name}")
            tensors[name] = torch.from_numpy(arr.reshape(shape))
        return kv, tensors


def build_2d_rope(grid_h: int, grid_w: int, head_dim: int, device, dtype):
    # Qwen3-VL / Qwen4-VL 2D RoPE: half head_dim for row, half for col
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, 2, device=device, dtype=torch.float32) / half))
    rows = torch.arange(grid_h, device=device, dtype=torch.float32)
    cols = torch.arange(grid_w, device=device, dtype=torch.float32)
    rr, cc = torch.meshgrid(rows, cols, indexing="ij")
    rr = rr.reshape(-1)
    cc = cc.reshape(-1)
    freqs_r = torch.outer(rr, inv_freq)  # [N, half/2]
    freqs_c = torch.outer(cc, inv_freq)  # [N, half/2]
    freqs = torch.cat([freqs_r, freqs_c], dim=-1)  # [N, half]
    emb = torch.cat([freqs, freqs], dim=-1)  # [N, head_dim]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [1, n_heads, seq, head_dim], cos/sin: [seq, head_dim]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * c + rot * s


@torch.inference_mode()
def encode_image(mmproj_path: str, image_path: str, out_path: str, max_dim: int = 768):
    t0 = time.time()
    kv, tensors = load_gguf_tensors(mmproj_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    patch_size = int(kv.get("clip.vision.patch_size", 16))
    merge_size = int(kv.get("clip.vision.spatial_merge_size", 2))
    n_layers = int(kv.get("clip.vision.block_count", 27))
    n_heads = int(kv.get("clip.vision.attention.head_count", 16))
    dim = int(kv.get("clip.vision.embedding_length", 1152))
    head_dim = dim // n_heads
    eps = float(kv.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
    mean = kv.get("clip.vision.image_mean", [0.5, 0.5, 0.5])
    std = kv.get("clip.vision.image_std", [0.5, 0.5, 0.5])

    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    unit = patch_size * merge_size  # 32
    scale = min(1.0, max_dim / max(w, h))
    nw = max(unit, int(round((w * scale) / unit)) * unit)
    nh = max(unit, int(round((h * scale) / unit)) * unit)
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.Resampling.BICUBIC)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    for c in range(3):
        arr[..., c] = (arr[..., c] - mean[c]) / std[c]
    # [3, nh, nw]
    x_img = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)

    grid_h = nh // patch_size
    grid_w = nw // patch_size

    # Patch embedding: temporal 2-frame Conv3d folded as (w0 + w1) for static image
    w0 = tensors["v.patch_embd.weight"].to(device=device, dtype=dtype)
    if "v.patch_embd.weight.1" in tensors:
        w1 = tensors["v.patch_embd.weight.1"].to(device=device, dtype=dtype)
        w_patch = w0 + w1
    else:
        w_patch = w0
    b_patch = tensors["v.patch_embd.bias"].to(device=device, dtype=dtype)
    # w_patch: [1152, 3, 16, 16]
    patches = F.conv2d(x_img, w_patch, b_patch, stride=patch_size)  # [1, 1152, grid_h, grid_w]

    # Learned 2D position embeddings (bilinearly interpolated from 48x48)
    pos_emb = tensors["v.position_embd.weight"].to(device=device, dtype=torch.float32)  # [2304, 1152]
    base_grid = int(round(math.sqrt(pos_emb.shape[0])))
    pos_2d = pos_emb.reshape(base_grid, base_grid, dim).permute(2, 0, 1).unsqueeze(0)  # [1, 1152, 48, 48]
    if (grid_h, grid_w) != (base_grid, base_grid):
        pos_2d = F.interpolate(pos_2d, size=(grid_h, grid_w), mode="bilinear", align_corners=False)
    x = (patches + pos_2d.to(dtype)).flatten(2).transpose(1, 2)  # [1, N, 1152]

    cos, sin = build_2d_rope(grid_h, grid_w, head_dim, device, dtype)

    for i in range(n_layers):
        p = f"v.blk.{i}"
        ln1_w = tensors[f"{p}.ln1.weight"].to(device=device, dtype=dtype)
        ln1_b = tensors[f"{p}.ln1.bias"].to(device=device, dtype=dtype)
        h_norm = F.layer_norm(x, (dim,), ln1_w, ln1_b, eps)

        qkv_w = tensors[f"{p}.attn_qkv.weight"].to(device=device, dtype=dtype)
        qkv_b = tensors[f"{p}.attn_qkv.bias"].to(device=device, dtype=dtype)
        qkv = F.linear(h_norm, qkv_w, qkv_b)  # [1, N, 3*dim]
        q, k, v = qkv.chunk(3, dim=-1)
        bsz, seqlen, _ = q.shape
        q = q.view(bsz, seqlen, n_heads, head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, n_heads, head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, n_heads, head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v)  # [1, n_heads, N, head_dim]
        attn = attn.transpose(1, 2).reshape(bsz, seqlen, dim)

        out_w = tensors[f"{p}.attn_out.weight"].to(device=device, dtype=dtype)
        out_b = tensors[f"{p}.attn_out.bias"].to(device=device, dtype=dtype)
        x = x + F.linear(attn, out_w, out_b)

        ln2_w = tensors[f"{p}.ln2.weight"].to(device=device, dtype=dtype)
        ln2_b = tensors[f"{p}.ln2.bias"].to(device=device, dtype=dtype)
        h2 = F.layer_norm(x, (dim,), ln2_w, ln2_b, eps)

        up_w = tensors[f"{p}.ffn_up.weight"].to(device=device, dtype=dtype)
        up_b = tensors[f"{p}.ffn_up.bias"].to(device=device, dtype=dtype)
        dn_w = tensors[f"{p}.ffn_down.weight"].to(device=device, dtype=dtype)
        dn_b = tensors[f"{p}.ffn_down.bias"].to(device=device, dtype=dtype)
        ffn = F.linear(F.gelu(F.linear(h2, up_w, up_b)), dn_w, dn_b)
        x = x + ffn

    post_w = tensors["v.post_ln.weight"].to(device=device, dtype=dtype)
    post_b = tensors["v.post_ln.bias"].to(device=device, dtype=dtype)
    x = F.layer_norm(x, (dim,), post_w, post_b, eps)  # [1, grid_h*grid_w, 1152]

    # 2x2 spatial merge -> [N_vis, 4608]
    mh, mw = grid_h // merge_size, grid_w // merge_size
    x = x.view(mh, merge_size, mw, merge_size, dim)
    x = x.permute(0, 2, 1, 3, 4).reshape(mh * mw, merge_size * merge_size * dim)

    mm0_w = tensors["mm.0.weight"].to(device=device, dtype=dtype)
    mm0_b = tensors["mm.0.bias"].to(device=device, dtype=dtype)
    mm2_w = tensors["mm.2.weight"].to(device=device, dtype=dtype)
    mm2_b = tensors["mm.2.bias"].to(device=device, dtype=dtype)
    out = F.linear(F.gelu(F.linear(x, mm0_w, mm0_b)), mm2_w, mm2_b)  # [N_vis, 2048]

    out_f32 = out.float().cpu().contiguous().numpy()
    n_vis, out_dim = out_f32.shape
    with open(out_path, "wb") as f:
        f.write(struct.pack("<II", n_vis, out_dim))
        f.write(out_f32.tobytes())
    print(f"OK n_vis={n_vis} dim={out_dim} grid={grid_h}x{grid_w} time={time.time()-t0:.2f}s device={device}")


def run_daemon(mmproj_path: str):
    """Persistent vision encoder: keeps mmproj tensors in CPU RAM (0 VRAM idle),
    runs each request on CUDA FP16 Tensor Cores and frees VRAM immediately."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    t0 = time.time()
    kv, tensors = load_gguf_tensors(mmproj_path)
    print(f"READY device={device} load_s={time.time()-t0:.2f}", flush=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line or line == "QUIT":
            break
        parts = line.split("\t")
        if len(parts) < 2:
            print("ERR bad_args", flush=True)
            continue
        img_path, out_path = parts[0], parts[1]
        try:
            ts = time.time()
            with torch.no_grad():
                encode_with_loaded(kv, tensors, img_path, out_path, device, dtype)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"OK time={time.time()-ts:.2f}s", flush=True)
        except Exception as exc:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"ERR {exc}", flush=True)


def encode_with_loaded(kv, tensors, img_path: str, out_path: str, device, dtype):
    patch_size = int(kv.get("clip.vision.patch_size", 16))
    merge_size = int(kv.get("clip.vision.spatial_merge_size", 2))
    dim = int(kv.get("clip.vision.embedding_length", 1152))
    n_heads = int(kv.get("clip.vision.attention.head_count", 16))
    n_layers = int(kv.get("clip.vision.block_count", 27))
    eps = float(kv.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
    head_dim = dim // n_heads

    img_t, grid_h, grid_w = preprocess_image(img_path, patch_size, merge_size)
    img_t = img_t.to(device=device, dtype=dtype)
    patches = img_t.unfold(1, patch_size, patch_size).unfold(2, patch_size, patch_size)
    patches = patches.permute(1, 2, 0, 3, 4).contiguous().view(grid_h * grid_w, 3 * patch_size * patch_size)

    w0 = tensors["v.patch_embd.weight"].to(device=device, dtype=dtype).view(dim, -1)
    w1 = tensors["v.patch_embd.weight.1"].to(device=device, dtype=dtype).view(dim, -1)
    b_pe = tensors["v.patch_embd.bias"].to(device=device, dtype=dtype)
    x = F.linear(patches, w0) + F.linear(patches, w1) + b_pe

    pos_emb = tensors["v.position_embd.weight"].to(device=device, dtype=dtype)
    pos_side = int(round(math.sqrt(pos_emb.shape[0])))
    pos_2d = pos_emb.view(pos_side, pos_side, dim).permute(2, 0, 1).unsqueeze(0)
    pos_interp = F.interpolate(pos_2d.float(), size=(grid_h, grid_w), mode="bilinear", align_corners=True)
    pos_interp = pos_interp.squeeze(0).permute(1, 2, 0).reshape(grid_h * grid_w, dim).to(dtype)
    x = (x + pos_interp).unsqueeze(0)

    cos, sin = build_2d_rope(grid_h, grid_w, head_dim, device, dtype)
    for l in range(n_layers):
        p = f"v.blk.{l}"
        ln1_w = tensors[f"{p}.ln1.weight"].to(device=device, dtype=dtype)
        ln1_b = tensors[f"{p}.ln1.bias"].to(device=device, dtype=dtype)
        h_norm = F.layer_norm(x, (dim,), ln1_w, ln1_b, eps)
        qkv_w = tensors[f"{p}.attn_qkv.weight"].to(device=device, dtype=dtype)
        qkv_b = tensors[f"{p}.attn_qkv.bias"].to(device=device, dtype=dtype)
        q, k, v = F.linear(h_norm, qkv_w, qkv_b).chunk(3, dim=-1)
        bsz, seqlen, _ = q.shape
        q = apply_rope(q.view(bsz, seqlen, n_heads, head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(bsz, seqlen, n_heads, head_dim).transpose(1, 2), cos, sin)
        v = v.view(bsz, seqlen, n_heads, head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bsz, seqlen, dim)
        x = x + F.linear(attn, tensors[f"{p}.attn_out.weight"].to(device=device, dtype=dtype), tensors[f"{p}.attn_out.bias"].to(device=device, dtype=dtype))
        h2 = F.layer_norm(x, (dim,), tensors[f"{p}.ln2.weight"].to(device=device, dtype=dtype), tensors[f"{p}.ln2.bias"].to(device=device, dtype=dtype), eps)
        ffn = F.linear(F.gelu(F.linear(h2, tensors[f"{p}.ffn_up.weight"].to(device=device, dtype=dtype), tensors[f"{p}.ffn_up.bias"].to(device=device, dtype=dtype))), tensors[f"{p}.ffn_down.weight"].to(device=device, dtype=dtype), tensors[f"{p}.ffn_down.bias"].to(device=device, dtype=dtype))
        x = x + ffn

    x = F.layer_norm(x, (dim,), tensors["v.post_ln.weight"].to(device=device, dtype=dtype), tensors["v.post_ln.bias"].to(device=device, dtype=dtype), eps)
    mh, mw = grid_h // merge_size, grid_w // merge_size
    x = x.view(mh, merge_size, mw, merge_size, dim).permute(0, 2, 1, 3, 4).reshape(mh * mw, merge_size * merge_size * dim)
    out = F.linear(F.gelu(F.linear(x, tensors["mm.0.weight"].to(device=device, dtype=dtype), tensors["mm.0.bias"].to(device=device, dtype=dtype))), tensors["mm.2.weight"].to(device=device, dtype=dtype), tensors["mm.2.bias"].to(device=device, dtype=dtype))
    out_f32 = out.float().cpu().contiguous().numpy()
    n_vis, out_dim = out_f32.shape
    with open(out_path, "wb") as f:
        f.write(struct.pack("<II", n_vis, out_dim))
        f.write(out_f32.tobytes())


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--daemon":
        run_daemon(sys.argv[2])
    elif len(sys.argv) >= 4:
        encode_image(sys.argv[1], sys.argv[2], sys.argv[3])
    else:
        print("Usage: vision_encode.py <mmproj.gguf> <image> <out.vis> | --daemon <mmproj.gguf>", file=sys.stderr)
        sys.exit(2)
