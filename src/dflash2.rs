//! Native DFlash2 Block-Diffusion Speculative Drafter for Qwen4-35B-A3B.
//! Loads `models/dflash2/qwen4_dflash2.fqdf` (GPU Q8_0 ~285 MB + CPU RAM BF16 codebooks 254 MB)
//! and drafts up to 7 parallel tokens per step (B = 8 verification) with PLD K=7 hybrid fallback.

use crate::engine::{GpuWeight, Qwen4Engine};
use crate::ffi::*;
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

pub const DFLASH_MASK_TOKEN_ID: i32 = 248077;
pub const DFLASH_WINDOW: usize = 2048;
pub const DFLASH_LAYERS: usize = 5;
pub const DFLASH_HIDDEN: usize = 2048;
pub const DFLASH_FFN: usize = 6144;
pub const DFLASH_GROUPS: usize = 128; // 2048 / 16
pub const DFLASH_RANK: usize = 256;
pub const DFLASH_TOPK: usize = 16;
const QTYPE_Q8_0: i32 = 8;

struct DFlashLayer {
    input_ln: CudaBuf,
    post_ln: CudaBuf,
    q_proj: GpuWeight,
    k_proj: GpuWeight,
    v_proj: GpuWeight,
    o_proj: GpuWeight,
    q_norm: CudaBuf,
    k_norm: CudaBuf,
    gate_proj: GpuWeight,
    up_proj: GpuWeight,
    down_proj: GpuWeight,
    attn_conv_base0: CudaBuf,
    attn_conv_base1: CudaBuf,
    attn_conv_proj: GpuWeight,
    mlp_conv_base0: CudaBuf,
    mlp_conv_base1: CudaBuf,
    mlp_conv_proj: GpuWeight,
    k_cache: CudaBuf, // [2048, 2, 128] F32
    v_cache: CudaBuf, // [2048, 2, 128] F32
}

pub struct DFlash2Drafter {
    fc: GpuWeight,          // [2048, 10240] Q8_0
    hidden_norm: CudaBuf,   // [2048] F32
    final_norm: CudaBuf,    // [2048] F32
    hidden_proj: GpuWeight, // [256, 2048] Q8_0
    layers: Vec<DFlashLayer>,

    // CandidateSelector codebooks in CPU RAM (BF16 [248320, 256] each = 254 MB RAM, 0 MB VRAM!)
    pred_codebook: Vec<u16>,
    succ_codebook: Vec<u16>,

    // GPU scratch buffers (max batch = 16 for target ingest / 8 for draft block)
    d_ctx_in: CudaBuf,   // [16, 10240] F32
    d_ctx_feat: CudaBuf, // [16, 2048] F32
    d_x: CudaBuf,        // [8, 2048] F32
    d_res: CudaBuf,      // [8, 2048] F32
    d_tmp: CudaBuf,      // [8, 2048] F32
    d_coeffs: CudaBuf,   // [8, 512] F32
    d_d1: CudaBuf,       // [8, 2, 128] F32
    d_q: CudaBuf,        // [8, 2048] F32
    d_k: CudaBuf,        // [16, 256] F32
    d_v: CudaBuf,        // [16, 256] F32
    d_attn_out: CudaBuf, // [8, 2048] F32
    d_gate: CudaBuf,     // [8, 6144] F32
    d_up: CudaBuf,       // [8, 6144] F32
    d_logits: CudaBuf,   // [8, 248320] F32 (reused or small? 8 * 248320 * 4 = 7.9 MB)
    d_topk_ids: CudaBuf, // [8, 16] i32
    d_topk_vals: CudaBuf,// [8, 16] f32
    d_h_proj: CudaBuf,   // [8, 256] f32

    pub ctx_len: usize,
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub verify_cycles: u64,
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn read_u32(f: &mut File) -> Result<u32> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(f: &mut File) -> Result<u64> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

struct RawTensor {
    dtype: u32,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl DFlash2Drafter {
    pub fn try_load(path: &str) -> Result<Option<Self>> {
        let p = Path::new(path);
        if !p.exists() {
            return Ok(None);
        }
        let t0 = Instant::now();
        let mut f = File::open(p).with_context(|| format!("open {}", path))?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic[..5] != b"FQDF2" {
            bail!("Invalid FQDF2 magic in {}", path);
        }
        let n_tensors = read_u32(&mut f)? as usize;
        let mut map: HashMap<String, RawTensor> = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let nlen = read_u32(&mut f)? as usize;
            let dtype = read_u32(&mut f)?;
            let ndim = read_u32(&mut f)? as usize;
            let mut nb = vec![0u8; nlen];
            f.read_exact(&mut nb)?;
            let name = String::from_utf8(nb)?;
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(read_u64(&mut f)? as usize);
            }
            let dlen = read_u64(&mut f)? as usize;
            let mut data = vec![0u8; dlen];
            f.read_exact(&mut data)?;
            map.insert(name, RawTensor { dtype, shape, data });
        }

        let take_q80 = |m: &mut HashMap<String, RawTensor>, name: &str| -> Result<GpuWeight> {
            let t = m.remove(name).with_context(|| format!("missing {}", name))?;
            if t.dtype != 2 || t.shape.len() != 2 {
                bail!("expected Q8_0 2D tensor for {}", name);
            }
            let buf = CudaBuf::alloc(t.data.len())?;
            buf.copy_from_host(&t.data)?;
            Ok(GpuWeight {
                buf,
                qtype: QTYPE_Q8_0,
                out_dim: t.shape[0] as i32,
                in_dim: t.shape[1] as i32,
            })
        };
        let take_f32 = |m: &mut HashMap<String, RawTensor>, name: &str| -> Result<CudaBuf> {
            let t = m.remove(name).with_context(|| format!("missing {}", name))?;
            let buf = CudaBuf::alloc(t.data.len())?;
            buf.copy_from_host(&t.data)?;
            Ok(buf)
        };
        let take_conv_bases = |m: &mut HashMap<String, RawTensor>, name: &str| -> Result<(CudaBuf, CudaBuf)> {
            let t = m.remove(name).with_context(|| format!("missing {}", name))?;
            let half = t.data.len() / 2;
            let b0 = CudaBuf::alloc(half)?;
            let b1 = CudaBuf::alloc(half)?;
            b0.copy_from_host(&t.data[..half])?;
            b1.copy_from_host(&t.data[half..])?;
            Ok((b0, b1))
        };
        let take_bf16_ram = |m: &mut HashMap<String, RawTensor>, name: &str| -> Result<Vec<u16>> {
            let t = m.remove(name).with_context(|| format!("missing {}", name))?;
            let mut v = vec![0u16; t.data.len() / 2];
            for (i, ch) in t.data.chunks_exact(2).enumerate() {
                v[i] = u16::from_le_bytes([ch[0], ch[1]]);
            }
            Ok(v)
        };

        let fc = take_q80(&mut map, "fc.weight")?;
        let hidden_norm = take_f32(&mut map, "hidden_norm.weight")?;
        let final_norm = take_f32(&mut map, "norm.weight")?;
        let hidden_proj = take_q80(&mut map, "candidate_selector.hidden_projection.weight")?;
        let pred_codebook = take_bf16_ram(&mut map, "candidate_selector.predecessor_codebook")?;
        let succ_codebook = take_bf16_ram(&mut map, "candidate_selector.successor_codebook")?;

        let mut layers = Vec::with_capacity(DFLASH_LAYERS);
        for l in 0..DFLASH_LAYERS {
            let p = |s: &str| format!("layers.{}.{}", l, s);
            let (attn_conv_base0, attn_conv_base1) = take_conv_bases(&mut map, &p("attention_conv.base_kernel"))?;
            let (mlp_conv_base0, mlp_conv_base1) = take_conv_bases(&mut map, &p("mlp_conv.base_kernel"))?;
            layers.push(DFlashLayer {
                input_ln: take_f32(&mut map, &p("input_layernorm.weight"))?,
                post_ln: take_f32(&mut map, &p("post_attention_layernorm.weight"))?,
                q_proj: take_q80(&mut map, &p("self_attn.q_proj.weight"))?,
                k_proj: take_q80(&mut map, &p("self_attn.k_proj.weight"))?,
                v_proj: take_q80(&mut map, &p("self_attn.v_proj.weight"))?,
                o_proj: take_q80(&mut map, &p("self_attn.o_proj.weight"))?,
                q_norm: take_f32(&mut map, &p("self_attn.q_norm.weight"))?,
                k_norm: take_f32(&mut map, &p("self_attn.k_norm.weight"))?,
                gate_proj: take_q80(&mut map, &p("mlp.gate_proj.weight"))?,
                up_proj: take_q80(&mut map, &p("mlp.up_proj.weight"))?,
                down_proj: take_q80(&mut map, &p("mlp.down_proj.weight"))?,
                attn_conv_base0,
                attn_conv_base1,
                attn_conv_proj: take_q80(&mut map, &p("attention_conv.kernel_projection.weight"))?,
                mlp_conv_base0,
                mlp_conv_base1,
                mlp_conv_proj: take_q80(&mut map, &p("mlp_conv.kernel_projection.weight"))?,
                k_cache: CudaBuf::alloc_zero(DFLASH_WINDOW * 256 * 4)?,
                v_cache: CudaBuf::alloc_zero(DFLASH_WINDOW * 256 * 4)?,
            });
        }

        println!(
            "DFlash2 Drafter loaded in {:.2}s (5 layers Q8_0 ~285 MB VRAM + 20 MB KV + 254 MB RAM codebooks)",
            t0.elapsed().as_secs_f64()
        );

        Ok(Some(Self {
            fc,
            hidden_norm,
            final_norm,
            hidden_proj,
            layers,
            pred_codebook,
            succ_codebook,
            d_ctx_in: CudaBuf::alloc_zero(16 * 10240 * 4)?,
            d_ctx_feat: CudaBuf::alloc_zero(16 * DFLASH_HIDDEN * 4)?,
            d_x: CudaBuf::alloc_zero(8 * DFLASH_HIDDEN * 4)?,
            d_res: CudaBuf::alloc_zero(8 * DFLASH_HIDDEN * 4)?,
            d_tmp: CudaBuf::alloc_zero(16 * DFLASH_HIDDEN * 4)?,
            d_coeffs: CudaBuf::alloc_zero(8 * 512 * 4)?,
            d_d1: CudaBuf::alloc_zero(8 * 2 * DFLASH_GROUPS * 4)?,
            d_q: CudaBuf::alloc_zero(8 * DFLASH_HIDDEN * 4)?,
            d_k: CudaBuf::alloc_zero(16 * 256 * 4)?,
            d_v: CudaBuf::alloc_zero(16 * 256 * 4)?,
            d_attn_out: CudaBuf::alloc_zero(8 * DFLASH_HIDDEN * 4)?,
            d_gate: CudaBuf::alloc_zero(8 * DFLASH_FFN * 4)?,
            d_up: CudaBuf::alloc_zero(8 * DFLASH_FFN * 4)?,
            d_logits: CudaBuf::alloc_zero(8 * 248320 * 4)?,
            d_topk_ids: CudaBuf::alloc_zero(8 * DFLASH_TOPK * 4)?,
            d_topk_vals: CudaBuf::alloc_zero(8 * DFLASH_TOPK * 4)?,
            d_h_proj: CudaBuf::alloc_zero(8 * DFLASH_RANK * 4)?,
            ctx_len: 0,
            total_drafted: 0,
            total_accepted: 0,
            verify_cycles: 0,
        }))
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    /// Materialize `count` target tokens' tapped aux hidden states (`eng.d_aux_hidden [5, total_b, 2048]`)
    /// into the 5-layer sliding-window Draft KV cache at positions `start_pos..start_pos+count`.
    pub fn ingest_target_hidden(&mut self, eng: &Qwen4Engine, start_pos: usize, total_b: usize, count: usize) {
        if count == 0 {
            return;
        }
        let st = eng.stream;
        let row_bytes = DFLASH_HIDDEN * 4;
        unsafe {
            // Interleave [5, total_b, 2048] -> [count, 10240]
            for bi in 0..count {
                for tap in 0..5 {
                    let src = (eng.d_aux_hidden.ptr as *const u8)
                        .add((tap * total_b + bi) * row_bytes) as *const c_void;
                    let dst = (self.d_ctx_in.ptr as *mut u8)
                        .add((bi * 5 + tap) * row_bytes) as *mut c_void;
                    fg_cuda_memcpy_d2d_async(dst, src, row_bytes, st);
                }
            }
            fg_cuda_gemv(
                self.fc.qtype, self.fc.buf.ptr,
                self.d_ctx_in.as_f32(), self.d_tmp.as_f32(),
                self.fc.out_dim, self.fc.in_dim, count as i32, st,
            );
            fq_cuda_dflash_rmsnorm(
                self.d_tmp.as_f32(), self.hidden_norm.as_f32(), self.d_ctx_feat.as_f32(),
                DFLASH_HIDDEN as i32, count as i32, 1e-6, st,
            );
            for layer in &self.layers {
                fg_cuda_gemv(
                    layer.k_proj.qtype, layer.k_proj.buf.ptr,
                    self.d_ctx_feat.as_f32(), self.d_k.as_f32(),
                    layer.k_proj.out_dim, layer.k_proj.in_dim, count as i32, st,
                );
                fg_cuda_gemv(
                    layer.v_proj.qtype, layer.v_proj.buf.ptr,
                    self.d_ctx_feat.as_f32(), self.d_v.as_f32(),
                    layer.v_proj.out_dim, layer.v_proj.in_dim, count as i32, st,
                );
                fq_cuda_dflash_qk_norm_rope(
                    std::ptr::null_mut(),
                    self.d_k.as_f32(),
                    self.d_v.as_f32(),
                    std::ptr::null(),
                    layer.k_norm.as_f32(),
                    layer.k_cache.as_f32(),
                    layer.v_cache.as_f32(),
                    start_pos as i32,
                    DFLASH_WINDOW as i32,
                    count as i32,
                    1e-6,
                    10_000_000.0,
                    st,
                );
            }
        }
        self.ctx_len = start_pos + count;
    }

    /// Draft `draft_k` (1..=7) parallel tokens from `anchor_tok` at `anchor_pos`.
    pub fn draft_block(&mut self, eng: &Qwen4Engine, anchor_tok: i32, anchor_pos: usize, draft_k: usize) -> Vec<i32> {
        let k = draft_k.clamp(1, 7);
        let blk_len = k + 1;
        let st = eng.stream;

        // 1. Dequantize [anchor_tok, MASK, ..., MASK] embeddings on CPU -> upload to d_res
        let mut h_emb = vec![0.0f32; blk_len * DFLASH_HIDDEN];
        for bi in 0..blk_len {
            let tid = if bi == 0 { anchor_tok } else { DFLASH_MASK_TOKEN_ID };
            let uid = (tid.max(0) as usize).min(eng.cfg.n_vocab - 1);
            unsafe {
                let row_ptr = eng.token_embd_ram.ptr.add(uid * eng.token_embd_row_bytes);
                fg_cpu_dequant_q4k_row(row_ptr, h_emb.as_mut_ptr().add(bi * DFLASH_HIDDEN), DFLASH_HIDDEN as i32);
            }
        }
        unsafe {
            fg_cuda_memcpy_h2d_async(self.d_res.ptr, h_emb.as_ptr() as *const c_void, h_emb.len() * 4, st);
        }

        let ctx_end = self.ctx_len.min(anchor_pos);
        let ctx_start = ctx_end.saturating_sub(DFLASH_WINDOW.saturating_sub(blk_len));

        // 2. Run 5 DFlashDecoderLayers with dynamic grouped conv + sliding GQA + SwiGLU
        unsafe {
            fq_cuda_dflash_rmsnorm(
                self.d_res.as_f32(), self.layers[0].input_ln.as_f32(), self.d_x.as_f32(),
                DFLASH_HIDDEN as i32, blk_len as i32, 1e-6, st,
            );
            for li in 0..DFLASH_LAYERS {
                let layer = &self.layers[li];
                // Attention conv prepare
                fg_cuda_gemv(
                    layer.attn_conv_proj.qtype, layer.attn_conv_proj.buf.ptr,
                    self.d_x.as_f32(), self.d_coeffs.as_f32(),
                    layer.attn_conv_proj.out_dim, layer.attn_conv_proj.in_dim, blk_len as i32, st,
                );
                fq_cuda_dflash_conv_prepare(
                    self.d_coeffs.as_f32(), self.d_x.as_f32(), layer.attn_conv_base0.as_f32(),
                    self.d_tmp.as_f32(), self.d_d1.as_f32(),
                    blk_len as i32, blk_len as i32, DFLASH_HIDDEN as i32, DFLASH_GROUPS as i32, st,
                );
                // QKV + QK-Norm + RoPE (do NOT overwrite draft KV cache with MASK tokens)
                fg_cuda_gemv(layer.q_proj.qtype, layer.q_proj.buf.ptr, self.d_tmp.as_f32(), self.d_q.as_f32(), layer.q_proj.out_dim, layer.q_proj.in_dim, blk_len as i32, st);
                fg_cuda_gemv(layer.k_proj.qtype, layer.k_proj.buf.ptr, self.d_tmp.as_f32(), self.d_k.as_f32(), layer.k_proj.out_dim, layer.k_proj.in_dim, blk_len as i32, st);
                fg_cuda_gemv(layer.v_proj.qtype, layer.v_proj.buf.ptr, self.d_tmp.as_f32(), self.d_v.as_f32(), layer.v_proj.out_dim, layer.v_proj.in_dim, blk_len as i32, st);
                fq_cuda_dflash_qk_norm_rope(
                    self.d_q.as_f32(), self.d_k.as_f32(), std::ptr::null(),
                    layer.q_norm.as_f32(), layer.k_norm.as_f32(),
                    std::ptr::null_mut(), std::ptr::null_mut(),
                    anchor_pos as i32, DFLASH_WINDOW as i32, blk_len as i32, 1e-6, 10_000_000.0, st,
                );
                fq_cuda_dflash_gqa_attn(
                    self.d_q.as_f32(), self.d_k.as_f32(), self.d_v.as_f32(),
                    layer.k_cache.as_f32(), layer.v_cache.as_f32(), self.d_attn_out.as_f32(),
                    ctx_start as i32, ctx_end as i32, DFLASH_WINDOW as i32, blk_len as i32, st,
                );
                fg_cuda_gemv(layer.o_proj.qtype, layer.o_proj.buf.ptr, self.d_attn_out.as_f32(), self.d_tmp.as_f32(), layer.o_proj.out_dim, layer.o_proj.in_dim, blk_len as i32, st);
                // Attention conv finish + residual + post_ln
                fq_cuda_dflash_conv_finish_add_rmsnorm(
                    self.d_tmp.as_f32(), self.d_d1.as_f32(), layer.attn_conv_base1.as_f32(),
                    self.d_res.as_f32(), layer.post_ln.as_f32(),
                    self.d_x.as_f32(), self.d_res.as_f32(),
                    blk_len as i32, blk_len as i32, DFLASH_HIDDEN as i32, DFLASH_GROUPS as i32, 1e-6, st,
                );
                // MLP conv prepare + SwiGLU
                fg_cuda_gemv(
                    layer.mlp_conv_proj.qtype, layer.mlp_conv_proj.buf.ptr,
                    self.d_x.as_f32(), self.d_coeffs.as_f32(),
                    layer.mlp_conv_proj.out_dim, layer.mlp_conv_proj.in_dim, blk_len as i32, st,
                );
                fq_cuda_dflash_conv_prepare(
                    self.d_coeffs.as_f32(), self.d_x.as_f32(), layer.mlp_conv_base0.as_f32(),
                    self.d_tmp.as_f32(), self.d_d1.as_f32(),
                    blk_len as i32, blk_len as i32, DFLASH_HIDDEN as i32, DFLASH_GROUPS as i32, st,
                );
                fg_cuda_gemv(layer.gate_proj.qtype, layer.gate_proj.buf.ptr, self.d_tmp.as_f32(), self.d_gate.as_f32(), layer.gate_proj.out_dim, layer.gate_proj.in_dim, blk_len as i32, st);
                fg_cuda_gemv(layer.up_proj.qtype, layer.up_proj.buf.ptr, self.d_tmp.as_f32(), self.d_up.as_f32(), layer.up_proj.out_dim, layer.up_proj.in_dim, blk_len as i32, st);
                fq_cuda_dflash_silu_mul(self.d_gate.as_f32(), self.d_up.as_f32(), self.d_gate.as_f32(), (blk_len * DFLASH_FFN) as i32, st);
                fg_cuda_gemv(layer.down_proj.qtype, layer.down_proj.buf.ptr, self.d_gate.as_f32(), self.d_tmp.as_f32(), layer.down_proj.out_dim, layer.down_proj.in_dim, blk_len as i32, st);

                let next_norm = if li + 1 < DFLASH_LAYERS {
                    self.layers[li + 1].input_ln.as_f32()
                } else {
                    self.final_norm.as_f32()
                };
                fq_cuda_dflash_conv_finish_add_rmsnorm(
                    self.d_tmp.as_f32(), self.d_d1.as_f32(), layer.mlp_conv_base1.as_f32(),
                    self.d_res.as_f32(), next_norm,
                    self.d_x.as_f32(), self.d_res.as_f32(),
                    blk_len as i32, blk_len as i32, DFLASH_HIDDEN as i32, DFLASH_GROUPS as i32, 1e-6, st,
                );
            }

            // 3. Project proposal slots 1..=k through shared target LM head + top-16 + hidden_proj
            let prop_x = (self.d_x.ptr as *const u8).add(DFLASH_HIDDEN * 4) as *const f32;
            fg_cuda_gemv(
                eng.output_w.qtype, eng.output_w.buf.ptr,
                prop_x, self.d_logits.as_f32(),
                eng.output_w.out_dim, eng.output_w.in_dim, k as i32, st,
            );
            fq_cuda_dflash_row_topk16(
                self.d_logits.as_f32(), self.d_topk_ids.as_i32(), self.d_topk_vals.as_f32(),
                eng.cfg.n_vocab as i32, k as i32, st,
            );
            fg_cuda_gemv(
                self.hidden_proj.qtype, self.hidden_proj.buf.ptr,
                prop_x, self.d_h_proj.as_f32(),
                self.hidden_proj.out_dim, self.hidden_proj.in_dim, k as i32, st,
            );
            fg_cuda_stream_sync(st);
        }

        // 4. Copy tiny [k, 16] candidates + [k, 256] projected h to CPU and run CandidateSelector path walk!
        let mut cand_ids = vec![0i32; k * DFLASH_TOPK];
        let mut unary = vec![0.0f32; k * DFLASH_TOPK];
        let mut h_proj = vec![0.0f32; k * DFLASH_RANK];
        unsafe {
            fg_cuda_memcpy_d2h(cand_ids.as_mut_ptr() as *mut c_void, self.d_topk_ids.ptr, cand_ids.len() * 4);
            fg_cuda_memcpy_d2h(unary.as_mut_ptr() as *mut c_void, self.d_topk_vals.ptr, unary.len() * 4);
            fg_cuda_memcpy_d2h(h_proj.as_mut_ptr() as *mut c_void, self.d_h_proj.ptr, h_proj.len() * 4);
        }

        let mut chosen = Vec::with_capacity(k);
        let mut prev_tok = anchor_tok;
        let max_v = (self.pred_codebook.len() / DFLASH_RANK).saturating_sub(1);

        for e in 0..k {
            let p_id = (prev_tok.max(0) as usize).min(max_v);
            let p_row = &self.pred_codebook[p_id * DFLASH_RANK..(p_id + 1) * DFLASH_RANK];
            let h_row = &h_proj[e * DFLASH_RANK..(e + 1) * DFLASH_RANK];

            let mut ph = [0.0f32; DFLASH_RANK];
            for r in 0..DFLASH_RANK {
                ph[r] = bf16_to_f32(p_row[r]) * h_row[r];
            }

            let mut best_c = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for c in 0..DFLASH_TOPK {
                let cid = cand_ids[e * DFLASH_TOPK + c];
                let s_id = (cid.max(0) as usize).min(max_v);
                let s_row = &self.succ_codebook[s_id * DFLASH_RANK..(s_id + 1) * DFLASH_RANK];
                let mut dot = 0.0f32;
                for r in 0..DFLASH_RANK {
                    dot += ph[r] * bf16_to_f32(s_row[r]);
                }
                let sc = unary[e * DFLASH_TOPK + c] + dot;
                if sc > best_score {
                    best_score = sc;
                    best_c = c;
                }
            }
            let win_tok = cand_ids[e * DFLASH_TOPK + best_c];
            chosen.push(win_tok);
            prev_tok = win_tok;
        }
        chosen
    }

    /// One full Hybrid PLD (K=7) + DFlash2 (K=7) speculative verify cycle!
    pub fn speculative_step(
        &mut self,
        eng: &mut Qwen4Engine,
        anchor_tok: i32,
        anchor_pos: usize,
        draft_k: usize,
        temperature: f32,
        top_k: i32,
        min_p: f32,
    ) -> (Vec<i32>, i32) {
        let max_k = draft_k.clamp(1, 7).min(eng.cfg.max_ctx.saturating_sub(anchor_pos + 2));
        let mut verify_tokens = [0i32; 8];
        verify_tokens[0] = anchor_tok;

        let k_pld = crate::pld::lookup_draft_tokens(
            &eng.token_history,
            anchor_tok,
            max_k,
            &mut verify_tokens[1..8],
        );
        let k = if k_pld >= 3 {
            k_pld
        } else {
            let drafted = self.draft_block(eng, anchor_tok, anchor_pos, max_k);
            for (i, &t) in drafted.iter().enumerate() {
                verify_tokens[i + 1] = t;
            }
            drafted.len()
        };
        let b = k + 1;

        let target_preds = eng.forward_verify_batch_doorbell(&verify_tokens[..b], anchor_pos, temperature, top_k, min_p);

        let mut m = 0usize;
        let mut accepted = Vec::with_capacity(k);
        while m < k && target_preds[m] == verify_tokens[m + 1] {
            accepted.push(verify_tokens[m + 1]);
            m += 1;
        }
        let next_anchor = target_preds[m];

        eng.commit_verify_states(anchor_pos, m + 1);
        self.ingest_target_hidden(eng, anchor_pos, b, m + 1);

        self.total_drafted += k as u64;
        self.total_accepted += m as u64;
        self.verify_cycles += 1;

        (accepted, next_anchor)
    }

    pub fn avg_acceptance_len(&self) -> f64 {
        if self.verify_cycles == 0 {
            1.0
        } else {
            (self.total_accepted + self.verify_cycles) as f64 / self.verify_cycles as f64
        }
    }
}
