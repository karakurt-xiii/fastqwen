use crate::cache::{ElasticExpertCache, N_EXPERTS};
use crate::engram::EngramTable;
use crate::ffi::*;
use crate::gguf::GgufFile;
use anyhow::{bail, Context, Result};
use std::ffi::c_void;
use std::fs::File;
use std::time::Instant;

pub struct Qwen4Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub n_vocab: usize,
    pub is_recurrent: Vec<bool>,
    pub indexer_top_k: usize,
    pub compress_ratio: usize,
    pub ple_layer: Option<usize>,
    pub max_ctx: usize,
}

pub struct GpuWeight {
    pub buf: CudaBuf,
    pub qtype: i32,
    pub in_dim: i32,
    pub out_dim: i32,
}

pub struct GdnLayerWeights {
    pub attn_qkv_gate: GpuWeight, // [2048 -> 12288] Q4_K or Q6_K
    pub ssm_beta_alpha: GpuWeight,// [2048 -> 64] BF16
    pub ssm_conv1d: CudaBuf,      // [8192, 4] F32
    pub ssm_dt_bias: CudaBuf,     // [32] F32
    pub ssm_a: CudaBuf,           // [32] F32
    pub ssm_norm: CudaBuf,        // [128] F32
    pub ssm_out: GpuWeight,       // [4096 -> 2048] Q4_K
    // Mutable recurrent states in VRAM
    pub conv_hist: CudaBuf,       // [3, 8192] F32 (96 KB)
    pub ssm_state: CudaBuf,       // [32, 128, 128] F32 (2 MB)
    // Zero-copy speculative verify replay buffers (MAX_VERIFY_B = 4, ~296 KB/layer)
    pub saved_qkvz: CudaBuf,      // [4, 12288] F32
    pub saved_k: CudaBuf,         // [4, 2048] F32
    pub saved_v: CudaBuf,         // [4, 4096] F32
    pub saved_g: CudaBuf,         // [4, 32] F32
    pub saved_beta: CudaBuf,      // [4, 32] F32
}

pub struct QsaLayerWeights {
    pub attn_q: GpuWeight,        // [2048 -> 8192] Q4_K (interleaved [q|gate])
    pub attn_k: GpuWeight,        // [2048 -> 512] Q4_K
    pub attn_v: GpuWeight,        // [2048 -> 512] Q4_K or Q6_K
    pub attn_output: GpuWeight,   // [4096 -> 2048] Q4_K
    pub attn_q_norm: CudaBuf,     // [256] F32
    pub attn_k_norm: CudaBuf,     // [256] F32
    pub idx_q_proj: GpuWeight,    // [2048 -> 512] BF16
    pub idx_k_proj: GpuWeight,    // [2048 -> 128] BF16
    pub idx_q_norm: CudaBuf,      // [128] F32
    pub idx_k_norm: CudaBuf,      // [128] F32
    // Q8_0 KV Cache & FP16 Indexer K Cache in VRAM
    pub k_cache: CudaBuf,
    pub v_cache: CudaBuf,
    pub idx_k_raw_cache: CudaBuf,  // [max_ctx, 128] FP16
    pub idx_k_pool_cache: CudaBuf, // [max_ctx/4, 128] FP16
}

pub struct PleLayerWeights {
    pub ple_key: GpuWeight,       // [2048 -> 8192] Q4_K
    pub ple_value: GpuWeight,     // [2048 -> 2048] Q4_K
    pub ple_norm_key: CudaBuf,    // [8192] F32
    pub ple_norm_query: CudaBuf,  // [8192] F32
    pub ple_norm_conv: CudaBuf,   // [8192] F32
    pub ple_conv1d: CudaBuf,      // [8192, 4] BF16
    pub ple_conv_hist: CudaBuf,   // [9, 8192] F32 (288 KB)
    pub saved_ple_nc: CudaBuf,    // [4, 8192] F32 (128 KB, for speculative commit replay)
}

pub enum AttnBranch {
    Gdn(GdnLayerWeights),
    Qsa(QsaLayerWeights),
}

pub struct LayerWeights {
    // Hyper-Connections
    pub hc_attn_norm: CudaBuf,          // [8192] F32
    pub hc_attn_down_inject: GpuWeight, // [8192 -> 260] BF16
    pub hc_attn_up: GpuWeight,          // [256 -> 8192] BF16
    pub hc_ffn_norm: CudaBuf,           // [8192] F32
    pub hc_ffn_down_inject: GpuWeight,  // [8192 -> 260] BF16
    pub hc_ffn_up: GpuWeight,           // [256 -> 8192] BF16

    // Optional PLE (blk.1)
    pub ple: Option<PleLayerWeights>,

    // Token mixer (GDN or QSA)
    pub attn: AttnBranch,

    // MoE Router + Shared Expert (VRAM)
    pub router_w: GpuWeight,            // [2048 -> 256] F32
    pub shexp_gate_inp: CudaBuf,        // [2048] F32
    pub shexp_gate: GpuWeight,          // [2048 -> 512] Q4_K
    pub shexp_up: GpuWeight,            // [2048 -> 512] Q4_K
    pub shexp_down: GpuWeight,          // [512 -> 2048] Q4_K or Q6_K

    // 256 MoE Experts in 64B-aligned System RAM
    pub gate_up_exps: AlignedRamBuf,    // interleaved [256, 512, 2, row_bytes] Q4_K
    pub gate_up_exp_bytes: usize,
    pub down_exps: AlignedRamBuf,       // [256, 2048, row_bytes] Q4_K or Q6_K
    pub down_exp_bytes: usize,
    pub down_qtype: i32,
}

/// Mapped host/device per-step inputs for ZERO-copy CUDA Graph execution!
#[repr(C)]
pub struct StepInputMapped {
    pub ctrl: [u32; 4],         // [0]=seq, [1]=temp_bits, [2]=rng_seed, [3]=reserved
    pub pos: i32,               // current token position
    pub out_tok: i32,           // GPU sampler writes sampled token ID here!
    pub ple_ready: u32,         // CPU writes `seq` once parallel NVMe Engram lookup finishes (overlaps Layer 0!)
    pub _pad: [i32; 13],
    pub tok_emb: [f32; 2048],   // CPU dequantizes token_embd[tok] here (0.3 us!)
    pub ple_emb: [f32; 2048],   // CPU looks up 16 Engram heads here in parallel with Layer 0!
}

/// Mapped host/device per-step inputs for Batched-Doorbell MTP/DFlash2 Verification (B = 2..=8)!
#[repr(C)]
pub struct VerifyStepMapped {
    pub ctrl: [[u32; 4]; 8],        // per-batch [seq, temp_bits, rng_seed, samp_ctrl]
    pub positions: [i32; 8],        // [start_pos, start_pos+1, ...]
    pub out_toks: [i32; 8],         // GPU sampler writes target predictions here!
    pub ple_ready: u32,             // CPU writes `seq` once B parallel NVMe Engram lookups finish!
    pub _pad: [i32; 7],
    pub tok_emb: [f32; 8 * 2048],
    pub ple_emb: [f32; 8 * 2048],
}

/// Saved recurrent snapshot for multi-turn hybrid prefix cache (in System RAM, ~63 MB).
pub struct RecurrentSnapshot {
    pub token_count: usize,
    pub ple_conv_hist: Vec<u8>,
    pub gdn_conv_hists: Vec<Vec<u8>>,
    pub gdn_ssm_states: Vec<Vec<u8>>,
}

pub struct LmHeadLoraR1 {
    pub d_lora_a: CudaBuf,      // [n_embd] F32
    pub d_lora_b: CudaBuf,      // [n_vocab] F32
    pub d_dot_scratch: CudaBuf, // [8] F32
    pub scale: f32,
}

fn fp16_to_f32_cpu(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut mm = m;
            let mut ee = 127 - 14;
            while (mm & 0x400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            (s << 31) | ((ee as u32) << 23) | ((mm & 0x3FF) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xFF << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn try_load_adjacent_lm_head_lora(model_path: &str, n_embd: usize, n_vocab: usize) -> Option<LmHeadLoraR1> {
    let dir = std::path::Path::new(model_path).parent()?;
    let candidates = [
        dir.join("qwen4-35b-a3b-ru-fix.gguf"),
        dir.join("qwen4-35b-a3b-multilingual-fix.gguf"),
    ];
    let lora_path = candidates.into_iter().find(|p| p.exists())?;
    let gguf = GgufFile::open(lora_path.to_str()?).ok()?;
    let mut file = File::open(&lora_path).ok()?;
    let a_info = gguf.tensors.get("output.weight.lora_a")?;
    let b_info = gguf.tensors.get("output.weight.lora_b")?;
    let a_raw = gguf.read_tensor_bytes(&mut file, "output.weight.lora_a").ok()?;
    let b_raw = gguf.read_tensor_bytes(&mut file, "output.weight.lora_b").ok()?;

    let decode_vec = |raw: &[u8], qtype: u32, expected: usize| -> Option<Vec<f32>> {
        if qtype == 1 && raw.len() == expected * 2 {
            let mut v = Vec::with_capacity(expected);
            for ch in raw.chunks_exact(2) {
                v.push(fp16_to_f32_cpu(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Some(v)
        } else if qtype == 0 && raw.len() == expected * 4 {
            let mut v = Vec::with_capacity(expected);
            for ch in raw.chunks_exact(4) {
                v.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            Some(v)
        } else {
            None
        }
    };

    let a_f32 = decode_vec(&a_raw, a_info.qtype, n_embd)?;
    let b_f32 = decode_vec(&b_raw, b_info.qtype, n_vocab)?;
    let alpha = gguf.get_f32("adapter.lora.alpha").unwrap_or(1.0);
    let rank = a_info.dims.get(1).copied().unwrap_or(1).max(1) as f32;
    let scale = alpha / rank;

    let d_lora_a = CudaBuf::alloc(n_embd * 4).ok()?;
    let d_lora_b = CudaBuf::alloc(n_vocab * 4).ok()?;
    let d_dot_scratch = CudaBuf::alloc_zero(8 * 4).ok()?;
    unsafe {
        fg_cuda_memcpy_h2d(d_lora_a.ptr, a_f32.as_ptr() as *const c_void, n_embd * 4);
        fg_cuda_memcpy_h2d(d_lora_b.ptr, b_f32.as_ptr() as *const c_void, n_vocab * 4);
    }
    println!(
        "LM-Head LoRA (Rank-1)  : {} (alpha={:.2}, scale={:.2}, 1.0 MB VRAM)",
        lora_path.file_name().unwrap_or_default().to_string_lossy(),
        alpha,
        scale
    );
    Some(LmHeadLoraR1 {
        d_lora_a,
        d_lora_b,
        d_dot_scratch,
        scale,
    })
}

pub struct Qwen4Engine {
    pub cfg: Qwen4Config,
    pub stream: *mut c_void,

    // Token embeddings in RAM (saves 273 MB VRAM for ~150 more hot experts!)
    pub token_embd_ram: AlignedRamBuf,
    pub token_embd_row_bytes: usize,

    // Final HC head + LM head in VRAM
    pub output_hc_norm: CudaBuf,
    pub output_hc_down: GpuWeight,
    pub output_hc_up: GpuWeight,
    pub output_w: GpuWeight,
    pub lm_head_lora: Option<LmHeadLoraR1>,
    pub mmproj_path: Option<String>,
    pub vis_overrides: std::collections::HashMap<usize, Vec<f32>>,

    // Read-only NVMe SSD Engram table (0 B writes!)
    pub engram: Option<EngramTable>,

    // 40 Transformer layers
    pub layers: Vec<LayerWeights>,

    // Elastic 2-pool VRAM Hot-Expert Cache
    pub expert_cache: Option<ElasticExpertCache>,

    // Reusable GPU scratch buffers
    pub max_batch: usize,
    pub d_positions: CudaBuf,
    pub d_tok_emb: CudaBuf,
    pub d_ple_emb: CudaBuf,
    pub d_res_hc: CudaBuf,      // [B, 8192]
    pub d_hc_xn: CudaBuf,       // [B, 8192]
    pub d_hc_lo_inj: CudaBuf,   // [B, 260]
    pub d_hc_lo: CudaBuf,       // [B, 256]
    pub d_hc_inject: CudaBuf,   // [B, 4]
    pub d_hc_gate: CudaBuf,     // [B, 8192]
    pub d_cur: CudaBuf,         // [B, 2048]
    pub d_cur_q81: CudaBuf,     // [B, n_embd/32 * 40] pre-quantized Q8_1 of d_cur / d_ple_emb
    pub d_ple_key: CudaBuf,     // [B, 8192]
    pub d_ple_val: CudaBuf,     // [B, 2048]
    pub d_ple_gated: CudaBuf,   // [B, 8192]
    pub d_ple_nc: CudaBuf,      // [B, 8192]
    pub d_qkvz: CudaBuf,        // [B, 12288]
    pub d_ba: CudaBuf,          // [B, 64]
    pub d_gdn_q: CudaBuf,       // [B, 2048]
    pub d_gdn_k: CudaBuf,       // [B, 2048]
    pub d_gdn_v: CudaBuf,       // [B, 4096]
    pub d_gdn_beta: CudaBuf,    // [B, 32]
    pub d_gdn_g: CudaBuf,       // [B, 32]
    pub d_gdn_out: CudaBuf,     // [B, 4096]
    pub d_gdn_final: CudaBuf,   // [B, 4096]
    pub d_qsa_qfull: CudaBuf,   // [B, 8192]
    pub d_qsa_q: CudaBuf,       // [B, 4096]
    pub d_qsa_gate: CudaBuf,    // [B, 4096]
    pub d_qsa_k: CudaBuf,       // [B, 512]
    pub d_qsa_v: CudaBuf,       // [B, 512]
    pub d_idx_q: CudaBuf,       // [B, 512]
    pub d_idx_k: CudaBuf,       // [B, 128]
    pub d_attn_out: CudaBuf,    // [B, 4096]
    pub d_proj: CudaBuf,        // [B, 2048]
    pub d_router_logits: CudaBuf,// [B, 256]
    pub d_exp_ids: CudaBuf,     // [B, 8]
    pub d_exp_weights: CudaBuf, // [B, 8]
    pub d_hot_slots: CudaBuf,   // [B, 8]
    pub d_hot_mid: CudaBuf,     // [B * 8, 512]
    pub d_moe_hot: CudaBuf,     // [B, 2048]
    pub d_moe_cold: CudaBuf,    // [B, 2048]
    pub d_shexp_mid: CudaBuf,   // [B, 512]
    pub d_shexp_out: CudaBuf,   // [B, 2048]
    pub d_shexp_g: CudaBuf,     // [B]
    pub d_logits: CudaBuf,      // [B, vocab]
    pub d_slot_table: CudaBuf,  // [n_layer * 256] i32

    // Pinned host staging buffers
    pub h_positions: PinnedBuf,
    pub h_tok_emb: PinnedBuf,
    pub h_ple_emb: PinnedBuf,
    pub h_moe_in: PinnedBuf,
    pub h_exp_ids: PinnedBuf,
    pub h_exp_weights: PinnedBuf,
    pub h_hot_slots: PinnedBuf,
    pub h_moe_cold: PinnedBuf,
    pub h_logits: PinnedBuf,
    pub h_slot_table: PinnedBuf,

    // Single-Submission Mapped Doorbell (40 layers) + Mapped StepInput + 40-Layer CUDA Graph
    pub h_doorbell: *mut u8,
    pub d_doorbell: *mut u8,
    pub doorbell_stride: usize,
    pub doorbell_seq: u32,
    pub h_step_in: *mut StepInputMapped,
    pub d_step_in: *mut StepInputMapped,
    pub graph_doorbell: *mut c_void,
    pub slot_table_dirty: bool,

    // Batched-Doorbell MTP Verification (B = 2..=4) + Captured CUDA Graph
    pub h_batch_doorbell: *mut u8,
    pub d_batch_doorbell: *mut u8,
    pub batch_doorbell_stride: usize,
    pub batch_doorbell_seq: u32,
    pub h_verify_step: *mut VerifyStepMapped,
    pub d_verify_step: *mut VerifyStepMapped,
    pub graph_verify: *mut c_void,
    pub graph_verify_b: usize,
    pub graph_commit: [*mut c_void; 8], // captured 31-kernel GDN+PLE commit graphs for n_accepted = 1..=8!
    pub d_aux_hidden: CudaBuf,          // [5, max_batch, 2048] F32 tapped at target layers [19, 23, 27, 31, 35] for DFlash2!

    // Sequence token history (for PLE n-gram hashing + KV/SSM prefix cache)
    pub token_history: Vec<i32>,
    pub saved_snapshot: Option<RecurrentSnapshot>,
    pub rng_state: u64,

    // Telemetry
    pub expert_hits_hist: Vec<[u64; N_EXPERTS]>,
    pub prof_decode_steps: u64,
    pub prof_cold_experts: u64,
    pub prof_engram_us: f64,
    pub prof_doorbell_us: f64,
    pub prof_cpu_wait_us: f64,
    pub prof_cpu_work_us: f64,
    pub prof_tail_sync_us: f64,
    pub prof_slot_sync_us: f64,
}

impl Drop for Qwen4Engine {
    fn drop(&mut self) {
        if !self.graph_doorbell.is_null() {
            unsafe { fg_cuda_graph_destroy(self.graph_doorbell) };
        }
        if !self.graph_verify.is_null() {
            unsafe { fg_cuda_graph_destroy(self.graph_verify) };
        }
        for g in &mut self.graph_commit {
            if !g.is_null() {
                unsafe { fg_cuda_graph_destroy(*g) };
                *g = std::ptr::null_mut();
            }
        }
        if !self.stream.is_null() {
            unsafe { fg_cuda_stream_destroy(self.stream) };
        }
        if !self.h_doorbell.is_null() {
            unsafe { fg_cuda_free_host(self.h_doorbell as *mut c_void) };
        }
        if !self.h_step_in.is_null() {
            unsafe { fg_cuda_free_host(self.h_step_in as *mut c_void) };
        }
        if !self.h_batch_doorbell.is_null() {
            unsafe { fg_cuda_free_host(self.h_batch_doorbell as *mut c_void) };
        }
        if !self.h_verify_step.is_null() {
            unsafe { fg_cuda_free_host(self.h_verify_step as *mut c_void) };
        }
    }
}

#[inline(always)]
fn f32_to_fp16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x7F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (1 - exp);
        sign | (((m + 0x1000) >> 13) as u16)
    } else if exp >= 31 {
        sign | 0x7BFF
    } else {
        sign | ((exp as u16) << 10) | (((mant + 0x1000) >> 13) as u16)
    }
}

/// Losslessly quantize BF16 (qtype=30) or F32 (qtype=0) dense weight to Q8_0 (qtype=8) in RAM before H2D upload!
/// Saves ~343 MB VRAM (+190 more hot expert slots!) and cuts GPU dense read bandwidth by ~343 MB/token!
pub(crate) fn upload_weight_q80(gguf: &GgufFile, file: &mut File, name: &str) -> Result<GpuWeight> {
    let info = gguf.tensors.get(name).with_context(|| format!("Missing tensor {}", name))?;
    let in_dim = info.dims[0] as usize;
    let out_dim = if info.dims.len() >= 2 { info.dims[1] as usize } else { 1 };
    if (info.qtype != 30 && info.qtype != 0) || (in_dim % 32 != 0) {
        return upload_weight(gguf, file, name);
    }
    let raw = gguf.read_tensor_bytes(file, name)?;
    let n_elems = in_dim * out_dim;
    let n_blocks = n_elems / 32;
    let mut q8 = vec![0u8; n_blocks * 34];

    for b in 0..n_blocks {
        let mut vals = [0.0f32; 32];
        let mut amax = 0.0f32;
        if info.qtype == 30 {
            let base = b * 64;
            for i in 0..32 {
                let u = u16::from_le_bytes([raw[base + i * 2], raw[base + i * 2 + 1]]);
                let v = f32::from_bits((u as u32) << 16);
                vals[i] = v;
                amax = amax.max(v.abs());
            }
        } else {
            let base = b * 128;
            for i in 0..32 {
                let v = f32::from_le_bytes([
                    raw[base + i * 4],
                    raw[base + i * 4 + 1],
                    raw[base + i * 4 + 2],
                    raw[base + i * 4 + 3],
                ]);
                vals[i] = v;
                amax = amax.max(v.abs());
            }
        }
        let d = amax / 127.0;
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let dst = &mut q8[b * 34..(b + 1) * 34];
        let d16 = f32_to_fp16(d).to_le_bytes();
        dst[0] = d16[0];
        dst[1] = d16[1];
        for i in 0..32 {
            let q = (vals[i] * id).round().clamp(-127.0, 127.0) as i8;
            dst[2 + i] = q as u8;
        }
    }

    let buf = CudaBuf::alloc(q8.len())?;
    buf.copy_from_host(&q8)?;
    Ok(GpuWeight {
        buf,
        qtype: 8,
        in_dim: in_dim as i32,
        out_dim: out_dim as i32,
    })
}

#[inline]
pub(crate) fn pack_sampler_ctrl(min_p: f32, top_k: i32) -> u32 {
    let tk = if top_k <= 0 { 0u32 } else { (top_k as u32).min(32) };
    let mp = (min_p.clamp(0.0, 1.0) * 65535.0).round() as u32;
    (tk << 16) | (mp & 0xFFFF)
}

#[inline]
pub(crate) unsafe fn gemv_preq(
    w: &GpuWeight,
    x_f32: *const f32,
    x_q81: *const c_void,
    y: *mut f32,
    batch: i32,
    st: *mut c_void,
) {
    if matches!(w.qtype, 8 | 12 | 14 | 114) {
        fg_cuda_gemv_q81(w.qtype, w.buf.ptr, x_q81, y, w.out_dim, w.in_dim, batch, st);
    } else {
        fg_cuda_gemv(w.qtype, w.buf.ptr, x_f32, y, w.out_dim, w.in_dim, batch, st);
    }
}

fn repack_q6k_row_planar(raw: &[u8], out_dim: usize, in_dim: usize) -> Vec<u8> {
    let nb_row = in_dim / 256;
    let n_sg = nb_row / 8;
    let row_bytes = nb_row * 210;
    let mut dst = vec![0u8; raw.len()];
    for r in 0..out_dim {
        let src_r = &raw[r * row_bytes..(r + 1) * row_bytes];
        let dst_r = &mut dst[r * row_bytes..(r + 1) * row_bytes];
        for sg in 0..n_sg {
            let s = &src_r[sg * 1680..(sg + 1) * 1680];
            let d = &mut dst_r[sg * 1680..(sg + 1) * 1680];
            for lane in 0..32 {
                let h = lane >> 4;
                let p = (lane >> 3) & 1;
                let t = lane & 7;
                let ql_off = h * 64 + p * 32 + t * 4;
                for k in 0..4 {
                    let sb = &s[k * 210..];
                    d[lane * 16 + k * 4..lane * 16 + k * 4 + 4].copy_from_slice(&sb[ql_off..ql_off + 4]);
                    let sb2 = &s[(k + 4) * 210..];
                    d[512 + lane * 16 + k * 4..512 + lane * 16 + k * 4 + 4].copy_from_slice(&sb2[ql_off..ql_off + 4]);
                }
            }
            for qh_idx in 0..16 {
                let h = qh_idx >> 3;
                let t = qh_idx & 7;
                let qh_off = 128 + h * 32 + t * 4;
                for k in 0..4 {
                    let sb = &s[k * 210..];
                    d[1024 + qh_idx * 16 + k * 4..1024 + qh_idx * 16 + k * 4 + 4].copy_from_slice(&sb[qh_off..qh_off + 4]);
                    let sb2 = &s[(k + 4) * 210..];
                    d[1280 + qh_idx * 16 + k * 4..1280 + qh_idx * 16 + k * 4 + 4].copy_from_slice(&sb2[qh_off..qh_off + 4]);
                }
            }
            for sc_key in 0..8 {
                let h = sc_key >> 2;
                let p = (sc_key >> 1) & 1;
                let t2 = sc_key & 1;
                let sc_lo = 192 + h * 8 + p * 2 + t2;
                let sc_hi = 192 + h * 8 + (p + 2) * 2 + t2;
                for k in 0..8 {
                    let sb = &s[k * 210..];
                    d[1536 + sc_key * 16 + k * 2] = sb[sc_lo];
                    d[1536 + sc_key * 16 + k * 2 + 1] = sb[sc_hi];
                }
            }
            for k in 0..8 {
                let sb = &s[k * 210..];
                d[1664 + k * 2] = sb[208];
                d[1664 + k * 2 + 1] = sb[209];
            }
        }
    }
    dst
}

pub(crate) fn upload_weight(gguf: &GgufFile, file: &mut File, name: &str) -> Result<GpuWeight> {
    let info = gguf.tensors.get(name).with_context(|| format!("Missing tensor {}", name))?;
    let in_dim = info.dims[0] as usize;
    let out_dim = if info.dims.len() >= 2 { info.dims[1] as usize } else { 1 };
    let raw = gguf.read_tensor_bytes(file, name)?;
    if info.qtype == 14 && in_dim % 2048 == 0 {
        let planar = repack_q6k_row_planar(&raw, out_dim, in_dim);
        let buf = CudaBuf::alloc(planar.len())?;
        buf.copy_from_host(&planar)?;
        Ok(GpuWeight {
            buf,
            qtype: 114,
            in_dim: in_dim as i32,
            out_dim: out_dim as i32,
        })
    } else {
        let buf = CudaBuf::alloc(raw.len())?;
        buf.copy_from_host(&raw)?;
        Ok(GpuWeight {
            buf,
            qtype: info.qtype as i32,
            in_dim: in_dim as i32,
            out_dim: out_dim as i32,
        })
    }
}

pub(crate) fn upload_raw(gguf: &GgufFile, file: &mut File, name: &str) -> Result<CudaBuf> {
    let raw = gguf.read_tensor_bytes(file, name)?;
    let buf = CudaBuf::alloc(raw.len())?;
    buf.copy_from_host(&raw)?;
    Ok(buf)
}

impl Qwen4Engine {
    pub fn load(
        gguf: &GgufFile,
        max_ctx: usize,
        max_batch: usize,
        cache_mb_opt: Option<usize>,
        extra_vram_reserve_mb: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        unsafe { fg_cpu_pool_init() };

        let arch = gguf.get_str("general.architecture").unwrap_or("qwen4exp");
        if arch != "qwen4exp" {
            bail!("Expected general.architecture = qwen4exp, got {}", arch);
        }

        let n_layer = gguf.get_u32("qwen4exp.block_count").unwrap_or(40) as usize;
        let n_embd = gguf.get_u32("qwen4exp.embedding_length").unwrap_or(2048) as usize;
        let hc_count = gguf.get_u32("qwen4exp.hyper_connection.count").unwrap_or(4) as usize;
        let hc_low_rank = gguf.get_u32("qwen4exp.hyper_connection.low_rank").unwrap_or(256) as usize;
        let n_head = gguf.get_u32("qwen4exp.attention.head_count").unwrap_or(16) as usize;
        let n_head_kv = gguf.get_u32("qwen4exp.attention.head_count_kv").unwrap_or(2) as usize;
        let head_dim = gguf.get_u32("qwen4exp.attention.key_length").unwrap_or(256) as usize;
        let rope_dims = gguf.get_u32("qwen4exp.rope.dimension_count").unwrap_or(64) as usize;
        let rope_freq_base = gguf.get_f32("qwen4exp.rope.freq_base").unwrap_or(10_000_000.0);
        let rms_eps = gguf.get_f32("qwen4exp.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let n_expert = gguf.get_u32("qwen4exp.expert_count").unwrap_or(256) as usize;
        let n_expert_used = gguf.get_u32("qwen4exp.expert_used_count").unwrap_or(8) as usize;
        let n_ff_exp = gguf.get_u32("qwen4exp.expert_feed_forward_length").unwrap_or(512) as usize;
        let n_ff_shexp = gguf.get_u32("qwen4exp.expert_shared_feed_forward_length").unwrap_or(512) as usize;
        let indexer_top_k = gguf.get_u32("qwen4exp.attention.indexer.top_k").unwrap_or(2048) as usize;
        let compress_ratio = gguf
            .get_u32_vec("qwen4exp.attention.compress_ratios")
            .and_then(|v| v.into_iter().find(|&x| x > 0))
            .unwrap_or(4) as usize;
        let is_recurrent = gguf
            .get_bool_vec("qwen4exp.attention.recurrent_layers")
            .unwrap_or_else(|| (0..n_layer).map(|i| (i + 1) % 4 != 0).collect());
        let ple_layer = gguf
            .get_u32_vec("qwen4exp.ple.layers")
            .and_then(|v| v.first().map(|&x| x as usize));

        let out_info = gguf.tensors.get("output.weight").context("Missing output.weight")?;
        let n_vocab = out_info.dims[1] as usize;

        let cfg = Qwen4Config {
            n_layer, n_embd, hc_count, hc_low_rank, n_head, n_head_kv, head_dim,
            rope_dims, rope_freq_base, rms_eps, n_expert, n_expert_used,
            n_ff_exp, n_ff_shexp, n_vocab, is_recurrent: is_recurrent.clone(),
            indexer_top_k, compress_ratio, ple_layer, max_ctx,
        };

        println!(
            "Loading Qwen4-35B-A3B (qwen4exp): {} layers (30 GDN + 10 QSA), embd={}, hc={}x{}, MoE={}x{} top-{}, ctx={}",
            n_layer, n_embd, hc_count, hc_low_rank, n_expert, n_ff_exp, n_expert_used, max_ctx
        );

        let engram = EngramTable::open(gguf)?;
        let mut file = File::open(&gguf.path)?;

        // Keep token_embd.weight in RAM (273 MB) -> saves 273 MB VRAM for ~150 more hot experts!
        let te_info = gguf.tensors.get("token_embd.weight").context("Missing token_embd.weight")?;
        if te_info.qtype != 12 {
            bail!("Expected token_embd.weight to be Q4_K (12), got {}", te_info.qtype);
        }
        let mut token_embd_ram = AlignedRamBuf::alloc(te_info.nbytes)?;
        gguf.read_tensor_into(&mut file, "token_embd.weight", token_embd_ram.as_mut_slice())?;
        let token_embd_row_bytes = te_info.nbytes / n_vocab;

        // Upload final HC head (Q8_0) & LM Head (Q6_K) to VRAM
        let output_hc_norm = upload_raw(gguf, &mut file, "output_hc_norm.weight")?;
        let output_hc_down = upload_weight_q80(gguf, &mut file, "output_hc_down.weight")?;
        let output_hc_up = upload_weight_q80(gguf, &mut file, "output_hc_up.weight")?;
        let output_w = upload_weight(gguf, &mut file, "output.weight")?;
        let lm_head_lora = try_load_adjacent_lm_head_lora(&gguf.path, n_embd, n_vocab);
        let mmproj_path = std::path::Path::new(&gguf.path)
            .parent()
            .and_then(|dir| {
                let preferred = dir.join("mmproj-Qwen4-35B-A3B-F16.gguf");
                if preferred.exists() {
                    return preferred.to_str().map(|s| s.to_string());
                }
                std::fs::read_dir(dir).ok()?.flatten().find_map(|e| {
                    let p = e.path();
                    let name = p.file_name()?.to_string_lossy().to_lowercase();
                    if name.starts_with("mmproj") && name.ends_with(".gguf") {
                        p.to_str().map(|s| s.to_string())
                    } else {
                        None
                    }
                })
            });
        if let Some(ref mp) = mmproj_path {
            println!(
                "Vision mmproj (Qwen4-VL): {}",
                std::path::Path::new(mp).file_name().unwrap_or_default().to_string_lossy()
            );
        }

        // Q8_0 KV cache bytes per layer (QSA only: 10 layers!)
        let kv_elems = max_ctx * n_head_kv * head_dim;
        let kv_scale_bytes = max_ctx * n_head_kv * (head_dim / 32) * 2;
        let kv_buf_bytes = kv_elems + kv_scale_bytes;
        let idx_raw_bytes = 64 * 128 * 2;
        let idx_pool_bytes = ((max_ctx + 3) / 4) * 128 * 2;

        let mut layers = Vec::with_capacity(n_layer);
        let mut layer_is_q6 = Vec::with_capacity(n_layer);
        let mut down_q6_exp_bytes = 0usize;
        let mut down_q4_exp_bytes = 0usize;
        let mut gate_up_exp_bytes_global = 0usize;

        for l in 0..n_layer {
            let p = |s: &str| format!("blk.{}.{}", l, s);

            let hc_attn_norm = upload_raw(gguf, &mut file, &p("hc_attn_norm.weight"))?;
            let hc_attn_down_inject = upload_weight_q80(gguf, &mut file, &p("hc_attn_down_inject.weight"))?;
            let hc_attn_up = upload_weight_q80(gguf, &mut file, &p("hc_attn_up.weight"))?;
            let hc_ffn_norm = upload_raw(gguf, &mut file, &p("hc_ffn_norm.weight"))?;
            let hc_ffn_down_inject = upload_weight_q80(gguf, &mut file, &p("hc_ffn_down_inject.weight"))?;
            let hc_ffn_up = upload_weight_q80(gguf, &mut file, &p("hc_ffn_up.weight"))?;

            let ple = if ple_layer == Some(l) {
                Some(PleLayerWeights {
                    ple_key: upload_weight(gguf, &mut file, &p("ple_key.weight"))?,
                    ple_value: upload_weight(gguf, &mut file, &p("ple_value.weight"))?,
                    ple_norm_key: upload_raw(gguf, &mut file, &p("ple_norm_key.weight"))?,
                    ple_norm_query: upload_raw(gguf, &mut file, &p("ple_norm_query.weight"))?,
                    ple_norm_conv: upload_raw(gguf, &mut file, &p("ple_norm_conv.weight"))?,
                    ple_conv1d: upload_raw(gguf, &mut file, &p("ple_conv1d.weight"))?,
                    ple_conv_hist: CudaBuf::alloc_zero(9 * hc_count * n_embd * 4)?,
                    saved_ple_nc: CudaBuf::alloc_zero(8 * hc_count * n_embd * 4)?,
                })
            } else {
                None
            };

            let attn = if is_recurrent[l] {
                AttnBranch::Gdn(GdnLayerWeights {
                    attn_qkv_gate: upload_weight(gguf, &mut file, &p("attn_qkv_gate.weight"))?,
                    ssm_beta_alpha: upload_weight(gguf, &mut file, &p("ssm_beta_alpha.weight"))?,
                    ssm_conv1d: upload_raw(gguf, &mut file, &p("ssm_conv1d.weight"))?,
                    ssm_dt_bias: upload_raw(gguf, &mut file, &p("ssm_dt.bias"))?,
                    ssm_a: upload_raw(gguf, &mut file, &p("ssm_a"))?,
                    ssm_norm: upload_raw(gguf, &mut file, &p("ssm_norm.weight"))?,
                    ssm_out: upload_weight(gguf, &mut file, &p("ssm_out.weight"))?,
                    conv_hist: CudaBuf::alloc_zero(3 * 8192 * 4)?,
                    ssm_state: CudaBuf::alloc_zero(32 * 128 * 128 * 4)?,
                    saved_qkvz: CudaBuf::alloc_zero(8 * 12288 * 4)?,
                    saved_k: CudaBuf::alloc_zero(8 * 2048 * 4)?,
                    saved_v: CudaBuf::alloc_zero(8 * 4096 * 4)?,
                    saved_g: CudaBuf::alloc_zero(8 * 32 * 4)?,
                    saved_beta: CudaBuf::alloc_zero(8 * 32 * 4)?,
                })
            } else {
                AttnBranch::Qsa(QsaLayerWeights {
                    attn_q: upload_weight(gguf, &mut file, &p("attn_q.weight"))?,
                    attn_k: upload_weight(gguf, &mut file, &p("attn_k.weight"))?,
                    attn_v: upload_weight(gguf, &mut file, &p("attn_v.weight"))?,
                    attn_output: upload_weight(gguf, &mut file, &p("attn_output.weight"))?,
                    attn_q_norm: upload_raw(gguf, &mut file, &p("attn_q_norm.weight"))?,
                    attn_k_norm: upload_raw(gguf, &mut file, &p("attn_k_norm.weight"))?,
                    idx_q_proj: upload_weight(gguf, &mut file, &p("indexer.q_proj.weight"))?,
                    idx_k_proj: upload_weight(gguf, &mut file, &p("indexer.k_proj.weight"))?,
                    idx_q_norm: upload_raw(gguf, &mut file, &p("indexer.q_norm.weight"))?,
                    idx_k_norm: upload_raw(gguf, &mut file, &p("indexer.k_norm.weight"))?,
                    k_cache: CudaBuf::alloc_zero(kv_buf_bytes)?,
                    v_cache: CudaBuf::alloc_zero(kv_buf_bytes)?,
                    idx_k_raw_cache: CudaBuf::alloc_zero(idx_raw_bytes)?,
                    idx_k_pool_cache: CudaBuf::alloc_zero(idx_pool_bytes)?,
                })
            };

            let router_w = upload_weight_q80(gguf, &mut file, &p("ffn_gate_inp.weight"))?;
            let shexp_gate_inp = upload_raw(gguf, &mut file, &p("ffn_gate_inp_shexp.weight"))?;
            let shexp_gate = upload_weight(gguf, &mut file, &p("ffn_gate_shexp.weight"))?;
            let shexp_up = upload_weight(gguf, &mut file, &p("ffn_up_shexp.weight"))?;
            let shexp_down = upload_weight(gguf, &mut file, &p("ffn_down_shexp.weight"))?;

            // Load ffn_gate_exps + ffn_up_exps and pack interleaved [gate_r, up_r] into aligned RAM!
            let g_info = gguf.tensors.get(&p("ffn_gate_exps.weight")).context("Missing ffn_gate_exps")?;
            let u_info = gguf.tensors.get(&p("ffn_up_exps.weight")).context("Missing ffn_up_exps")?;
            let g_raw = gguf.read_tensor_bytes(&mut file, &p("ffn_gate_exps.weight"))?;
            let u_raw = gguf.read_tensor_bytes(&mut file, &p("ffn_up_exps.weight"))?;
            let row_bytes = (n_embd / 256) * 144; // Q4_K
            let gate_up_total = g_info.nbytes + u_info.nbytes;
            let gate_up_exp_bytes = gate_up_total / n_expert;
            gate_up_exp_bytes_global = gate_up_exp_bytes;
            let gate_up_exps = AlignedRamBuf::alloc(gate_up_total)?;
            unsafe {
                fg_cpu_pack_interleaved_gate_up(
                    g_raw.as_ptr(), u_raw.as_ptr(), gate_up_exps.ptr,
                    n_expert as i32, n_ff_exp as i32, row_bytes,
                );
            }

            // Load ffn_down_exps into aligned RAM
            let dn_info = gguf.tensors.get(&p("ffn_down_exps.weight")).context("Missing ffn_down_exps")?;
            let down_qtype = dn_info.qtype as i32;
            let down_exp_bytes = dn_info.nbytes / n_expert;
            let mut down_exps = AlignedRamBuf::alloc(dn_info.nbytes)?;
            gguf.read_tensor_into(&mut file, &p("ffn_down_exps.weight"), down_exps.as_mut_slice())?;

            let is_q6 = down_qtype == 14;
            layer_is_q6.push(is_q6);
            if is_q6 { down_q6_exp_bytes = down_exp_bytes; } else { down_q4_exp_bytes = down_exp_bytes; }

            layers.push(LayerWeights {
                hc_attn_norm, hc_attn_down_inject, hc_attn_up,
                hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up,
                ple, attn, router_w, shexp_gate_inp, shexp_gate, shexp_up, shexp_down,
                gate_up_exps, gate_up_exp_bytes, down_exps, down_exp_bytes, down_qtype,
            });
        }

        let stream = unsafe { fg_cuda_stream_create() };
        unsafe { fg_cuda_init_graph_scratch(max_batch as i32, max_ctx as i32) };

        let hc_dim = hc_count * n_embd;
        let d_positions = CudaBuf::alloc(max_batch * 4)?;
        let d_tok_emb = CudaBuf::alloc(max_batch * n_embd * 4)?;
        let d_ple_emb = CudaBuf::alloc(max_batch * n_embd * 4)?;
        let d_res_hc = CudaBuf::alloc(max_batch * hc_dim * 4)?;
        let d_hc_xn = CudaBuf::alloc(max_batch * hc_dim * 4)?;
        let d_hc_lo_inj = CudaBuf::alloc(max_batch * (hc_low_rank + hc_count) * 4)?;
        let d_hc_lo = CudaBuf::alloc(max_batch * hc_low_rank * 4)?;
        let d_hc_inject = CudaBuf::alloc(max_batch * hc_count * 4)?;
        let d_hc_gate = CudaBuf::alloc(max_batch * hc_dim * 4)?;
        let d_cur = CudaBuf::alloc(max_batch * n_embd * 4)?;
        let d_cur_q81 = CudaBuf::alloc(max_batch * (n_embd / 32) * 40)?;
        let d_ple_key = CudaBuf::alloc(max_batch * hc_dim * 4)?;
        let d_ple_val = CudaBuf::alloc(max_batch * n_embd * 4)?;
        let d_ple_gated = CudaBuf::alloc(max_batch * hc_dim * 4)?;
        let d_ple_nc = CudaBuf::alloc(max_batch * hc_dim * 4)?;
        let d_qkvz = CudaBuf::alloc(max_batch * 12288 * 4)?;
        let d_ba = CudaBuf::alloc(max_batch * 64 * 4)?;
        let d_gdn_q = CudaBuf::alloc(max_batch * 2048 * 4)?;
        let d_gdn_k = CudaBuf::alloc(max_batch * 2048 * 4)?;
        let d_gdn_v = CudaBuf::alloc(max_batch * 4096 * 4)?;
        let d_gdn_beta = CudaBuf::alloc(max_batch * 32 * 4)?;
        let d_gdn_g = CudaBuf::alloc(max_batch * 32 * 4)?;
        let d_gdn_out = CudaBuf::alloc(max_batch * 4096 * 4)?;
        let d_gdn_final = CudaBuf::alloc(max_batch * 4096 * 4)?;
        let d_qsa_qfull = CudaBuf::alloc(max_batch * 8192 * 4)?;
        let d_qsa_q = CudaBuf::alloc(max_batch * 4096 * 4)?;
        let d_qsa_gate = CudaBuf::alloc(max_batch * 4096 * 4)?;
        let d_qsa_k = CudaBuf::alloc(max_batch * 512 * 4)?;
        let d_qsa_v = CudaBuf::alloc(max_batch * 512 * 4)?;
        let d_idx_q = CudaBuf::alloc(max_batch * 512 * 4)?;
        let d_idx_k = CudaBuf::alloc(max_batch * 128 * 4)?;
        let d_attn_out = CudaBuf::alloc(max_batch * 4096 * 4)?;
        let d_proj = CudaBuf::alloc(max_batch * n_embd * 4)?;
        let d_router_logits = CudaBuf::alloc(max_batch * n_expert * 4)?;
        let d_exp_ids = CudaBuf::alloc(max_batch * 8 * 4)?;
        let d_exp_weights = CudaBuf::alloc(max_batch * 8 * 4)?;
        let d_hot_slots = CudaBuf::alloc(max_batch * 8 * 4)?;
        let d_hot_mid = CudaBuf::alloc(max_batch * 8 * n_ff_exp * 4)?;
        let d_moe_hot = CudaBuf::alloc(max_batch * n_embd * 4)?;
        let d_moe_cold = CudaBuf::alloc(max_batch * n_embd * 4)?;
        let d_shexp_mid = CudaBuf::alloc(max_batch * n_ff_shexp * 4)?;
        let d_shexp_out = CudaBuf::alloc(max_batch * n_embd * 4)?;
        let d_shexp_g = CudaBuf::alloc(max_batch * 4)?;
        let d_logits = CudaBuf::alloc(8 * n_vocab * 4)?;
        let d_slot_table = CudaBuf::alloc_zero(n_layer * N_EXPERTS * 4)?;
        let d_aux_hidden = CudaBuf::alloc_zero(5 * max_batch * n_embd * 4)?;

        let h_positions = PinnedBuf::alloc(max_batch * 4)?;
        let h_tok_emb = PinnedBuf::alloc(max_batch * n_embd * 4)?;
        let h_ple_emb = PinnedBuf::alloc(max_batch * n_embd * 4)?;
        let h_moe_in = PinnedBuf::alloc(max_batch * n_embd * 4)?;
        let h_exp_ids = PinnedBuf::alloc(max_batch * 8 * 4)?;
        let h_exp_weights = PinnedBuf::alloc(max_batch * 8 * 4)?;
        let h_hot_slots = PinnedBuf::alloc(max_batch * 8 * 4)?;
        let h_moe_cold = PinnedBuf::alloc(max_batch * n_embd * 4)?;
        let h_logits = PinnedBuf::alloc(8 * n_vocab * 4)?;
        let mut h_slot_table = PinnedBuf::alloc(n_layer * N_EXPERTS * 4)?;
        for s in h_slot_table.as_i32_mut(n_layer * N_EXPERTS) {
            *s = -1;
        }
        unsafe {
            fg_cuda_memcpy_h2d(d_slot_table.ptr, h_slot_table.ptr as *const c_void, n_layer * N_EXPERTS * 4);
        }

        // Mapped Doorbell (40 layers) + Mapped StepInput
        let doorbell_stride = unsafe { fg_doorbell_layer_stride() };
        let mut d_db_void: *mut c_void = std::ptr::null_mut();
        let h_doorbell = unsafe { fg_cuda_malloc_mapped(n_layer * doorbell_stride, &mut d_db_void) } as *mut u8;
        let d_doorbell = d_db_void as *mut u8;

        let mut d_step_void: *mut c_void = std::ptr::null_mut();
        let h_step_in = unsafe { fg_cuda_malloc_mapped(std::mem::size_of::<StepInputMapped>(), &mut d_step_void) } as *mut StepInputMapped;
        let d_step_in = d_step_void as *mut StepInputMapped;

        // Mapped Batched Doorbell (40 layers, B <= 4) + Mapped VerifyStep
        let batch_doorbell_stride = unsafe { fg_batch_doorbell_layer_stride() };
        let mut d_bdb_void: *mut c_void = std::ptr::null_mut();
        let h_batch_doorbell = unsafe { fg_cuda_malloc_mapped(n_layer * batch_doorbell_stride, &mut d_bdb_void) } as *mut u8;
        let d_batch_doorbell = d_bdb_void as *mut u8;

        let mut d_vstep_void: *mut c_void = std::ptr::null_mut();
        let h_verify_step = unsafe { fg_cuda_malloc_mapped(std::mem::size_of::<VerifyStepMapped>(), &mut d_vstep_void) } as *mut VerifyStepMapped;
        let d_verify_step = d_vstep_void as *mut VerifyStepMapped;

        // Measure remaining free VRAM and allocate Elastic Hot-Expert Cache while strictly keeping >= 620 MB WDDM headroom (+ MTP reserve)!
        let (mut free_b, mut total_b) = (0usize, 0usize);
        unsafe { fg_cuda_mem_info(&mut free_b, &mut total_b) };
        let free_mb = free_b / (1024 * 1024);
        let total_mb = total_b / (1024 * 1024);
        println!("VRAM after dense + {}K KV + states: {} MiB free / {} MiB total", max_ctx / 1024, free_mb, total_mb);

        let reserve_mb = 950 + extra_vram_reserve_mb;
        let cache_mb = match cache_mb_opt {
            Some(m) => m,
            None => free_mb.saturating_sub(reserve_mb),
        };
        let expert_cache = if cache_mb >= 64 {
            Some(ElasticExpertCache::new(
                layer_is_q6,
                gate_up_exp_bytes_global,
                down_q6_exp_bytes,
                down_q4_exp_bytes,
                cache_mb,
            )?)
        } else {
            None
        };

        unsafe { fg_cuda_mem_info(&mut free_b, &mut total_b) };
        println!(
            "Model loaded in {:.2} s | Final WDDM VRAM headroom: {} MiB free",
            t0.elapsed().as_secs_f64(),
            free_b / (1024 * 1024),
        );

        Ok(Self {
            cfg, stream, token_embd_ram, token_embd_row_bytes,
            output_hc_norm, output_hc_down, output_hc_up, output_w, lm_head_lora,
            mmproj_path,
            vis_overrides: std::collections::HashMap::new(),
            engram, layers, expert_cache, max_batch,
            d_positions, d_tok_emb, d_ple_emb, d_res_hc, d_hc_xn, d_hc_lo_inj, d_hc_lo, d_hc_inject, d_hc_gate, d_cur, d_cur_q81,
            d_ple_key, d_ple_val, d_ple_gated, d_ple_nc,
            d_qkvz, d_ba, d_gdn_q, d_gdn_k, d_gdn_v, d_gdn_beta, d_gdn_g, d_gdn_out, d_gdn_final,
            d_qsa_qfull, d_qsa_q, d_qsa_gate, d_qsa_k, d_qsa_v, d_idx_q, d_idx_k, d_attn_out, d_proj,
            d_router_logits, d_exp_ids, d_exp_weights, d_hot_slots, d_hot_mid, d_moe_hot, d_moe_cold,
            d_shexp_mid, d_shexp_out, d_shexp_g, d_logits, d_slot_table,
            h_positions, h_tok_emb, h_ple_emb, h_moe_in, h_exp_ids, h_exp_weights, h_hot_slots, h_moe_cold, h_logits, h_slot_table,
            h_doorbell, d_doorbell, doorbell_stride, doorbell_seq: 0,
            h_step_in, d_step_in, graph_doorbell: std::ptr::null_mut(), slot_table_dirty: true,
            h_batch_doorbell, d_batch_doorbell, batch_doorbell_stride, batch_doorbell_seq: 0,
            h_verify_step, d_verify_step, graph_verify: std::ptr::null_mut(), graph_verify_b: 0,
            graph_commit: [std::ptr::null_mut(); 8],
            d_aux_hidden,
            token_history: Vec::with_capacity(max_ctx),
            saved_snapshot: None,
            rng_state: 0x9E37_79B9_7F4A_7C15,
            expert_hits_hist: vec![[0u64; N_EXPERTS]; n_layer],
            prof_decode_steps: 0,
            prof_cold_experts: 0,
            prof_engram_us: 0.0,
            prof_doorbell_us: 0.0,
            prof_cpu_wait_us: 0.0,
            prof_cpu_work_us: 0.0,
            prof_tail_sync_us: 0.0,
            prof_slot_sync_us: 0.0,
        })
    }

    pub fn reset_state(&mut self) {
        self.token_history.clear();
        self.saved_snapshot = None;
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                ple.ple_conv_hist.zero();
            }
            match &layer.attn {
                AttnBranch::Gdn(gdn) => {
                    gdn.conv_hist.zero();
                    gdn.ssm_state.zero();
                }
                AttnBranch::Qsa(_) => {}
            }
        }
        unsafe { fg_cuda_stream_sync(self.stream) };
    }

    pub fn save_recurrent_snapshot(&mut self) -> Result<()> {
        unsafe { fg_cuda_stream_sync(self.stream) };
        let mut ple_conv_hist = Vec::new();
        let mut gdn_conv_hists = Vec::new();
        let mut gdn_ssm_states = Vec::new();
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                let mut v = vec![0u8; ple.ple_conv_hist.bytes];
                ple.ple_conv_hist.copy_to_host(&mut v)?;
                ple_conv_hist = v;
            }
            if let AttnBranch::Gdn(gdn) = &layer.attn {
                let mut ch = vec![0u8; gdn.conv_hist.bytes];
                let mut ss = vec![0u8; gdn.ssm_state.bytes];
                gdn.conv_hist.copy_to_host(&mut ch)?;
                gdn.ssm_state.copy_to_host(&mut ss)?;
                gdn_conv_hists.push(ch);
                gdn_ssm_states.push(ss);
            }
        }
        self.saved_snapshot = Some(RecurrentSnapshot {
            token_count: self.token_history.len(),
            ple_conv_hist,
            gdn_conv_hists,
            gdn_ssm_states,
        });
        Ok(())
    }

    pub fn invalidate_prefix_cache(&mut self) {
        self.saved_snapshot = None;
        self.token_history.clear();
    }

    /// Hybrid prefix-cached prefill for multi-turn chat:
    /// Restores GDN+PLE recurrent snapshot (~10 ms) if `prompt_ids` extends our saved snapshot prefix,
    /// otherwise performs a clean reset + batched prefill (guaranteed 100% mathematically exact!).
    pub fn prefill_cached(
        &mut self,
        prompt_ids: &[i32],
        mtp: Option<&mut crate::mtp::MtpHead>,
    ) -> Result<(i32, usize)> {
        self.prefill_cached_with_prefix_save(prompt_ids, mtp, None)
    }

    /// Hybrid prefix-cached prefill with optional intermediate snapshot checkpoint at `save_prefix_at` tokens
    /// so shared system/context prefixes (batch tasks) or multi-round tool calls reuse KV/GDN state.
    pub fn prefill_cached_with_prefix_save(
        &mut self,
        prompt_ids: &[i32],
        mut mtp: Option<&mut crate::mtp::MtpHead>,
        save_prefix_at: Option<usize>,
    ) -> Result<(i32, usize)> {
        let mut resume_pos = 0usize;
        if let Some(ref snap) = self.saved_snapshot {
            let n = snap.token_count;
            if n > 0
                && prompt_ids.len() > n
                && self.token_history.len() >= n
                && self.token_history[..n] == prompt_ids[..n]
            {
                if self.restore_recurrent_snapshot()? {
                    let mtp_ok = match mtp.as_deref_mut() {
                        Some(m) => m.restore_h_anchor_snapshot()?,
                        None => true,
                    };
                    if mtp_ok {
                        resume_pos = n;
                    }
                }
            }
        }

        if resume_pos == 0 {
            self.reset_state();
            if let Some(m) = mtp.as_deref_mut() {
                m.pending_refresh_toks.clear();
            }
        }

        let newly_prefilled = prompt_ids.len().saturating_sub(resume_pos);
        let hc_bytes = self.cfg.hc_count * self.cfg.n_embd * 4;

        if let Some(k) = save_prefix_at {
            if k > resume_pos && k < prompt_ids.len() {
                let _ = match mtp.as_deref_mut() {
                    Some(m) => m.prefill_with_mtp_from(self, &prompt_ids[..k], resume_pos)?,
                    None => {
                        let mut p = resume_pos;
                        while p < k {
                            let chunk_end = (p + self.max_batch).min(k);
                            self.forward(&prompt_ids[p..chunk_end], p, false)?;
                            p = chunk_end;
                        }
                        0
                    }
                };
                self.save_recurrent_snapshot()?;
                if let Some(m) = mtp.as_deref_mut() {
                    m.save_h_anchor_snapshot(hc_bytes)?;
                }
                resume_pos = k;
            }
        }

        let next_tok = match mtp.as_deref_mut() {
            Some(m) => m.prefill_with_mtp_from(self, prompt_ids, resume_pos)?,
            None => {
                let mut p = resume_pos;
                let mut nt = 0i32;
                while p < prompt_ids.len() {
                    let chunk_end = (p + self.max_batch).min(prompt_ids.len());
                    let is_last = chunk_end == prompt_ids.len();
                    let logits = self.forward(&prompt_ids[p..chunk_end], p, is_last)?;
                    if is_last {
                        nt = sample_argmax(logits);
                    }
                    p = chunk_end;
                }
                nt
            }
        };

        if save_prefix_at == Some(prompt_ids.len()) && !prompt_ids.is_empty() {
            self.save_recurrent_snapshot()?;
            if let Some(m) = mtp.as_deref_mut() {
                m.save_h_anchor_snapshot(hc_bytes)?;
            }
        }

        self.warmup_cache_from_prefill();
        Ok((next_tok, newly_prefilled))
    }

    pub fn restore_recurrent_snapshot(&mut self) -> Result<bool> {
        let snap = match &self.saved_snapshot {
            Some(s) => s,
            None => return Ok(false),
        };
        let mut gdn_i = 0usize;
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                if !snap.ple_conv_hist.is_empty() {
                    ple.ple_conv_hist.copy_from_host(&snap.ple_conv_hist)?;
                }
            }
            if let AttnBranch::Gdn(gdn) = &layer.attn {
                gdn.conv_hist.copy_from_host(&snap.gdn_conv_hists[gdn_i])?;
                gdn.ssm_state.copy_from_host(&snap.gdn_ssm_states[gdn_i])?;
                gdn_i += 1;
            }
        }
        self.token_history.truncate(snap.token_count);
        Ok(true)
    }

    #[inline]
    fn dequant_token_row(&self, tok: i32, dst: &mut [f32]) {
        let tid = (tok.max(0) as usize).min(self.cfg.n_vocab - 1);
        unsafe {
            let row_ptr = self.token_embd_ram.ptr.add(tid * self.token_embd_row_bytes);
            fg_cpu_dequant_q4k_row(row_ptr, dst.as_mut_ptr(), self.cfg.n_embd as i32);
        }
    }

    #[inline]
    fn hist_token_at(&self, pos: isize, batch_tokens: &[i32], start_pos: usize) -> i32 {
        if pos < 0 {
            return -1;
        }
        let p = pos as usize;
        if p >= start_pos && p < start_pos + batch_tokens.len() {
            batch_tokens[p - start_pos]
        } else if p < self.token_history.len() {
            self.token_history[p]
        } else {
            -1
        }
    }

    fn sync_slot_table_if_dirty(&mut self) {
        if !self.slot_table_dirty {
            return;
        }
        let t0 = Instant::now();
        if let Some(cache) = &self.expert_cache {
            let n = self.cfg.n_layer * N_EXPERTS;
            cache.fill_slot_table(self.h_slot_table.as_i32_mut(n));
            unsafe {
                fg_cuda_memcpy_h2d_async(self.d_slot_table.ptr, self.h_slot_table.ptr as *const c_void, n * 4, self.stream);
            }
        }
        self.slot_table_dirty = false;
        self.prof_slot_sync_us += t0.elapsed().as_secs_f64() * 1e6;
    }

    pub fn warmup_cache_from_prefill(&mut self) {
        let Some(cache) = &mut self.expert_cache else { return };
        let mut cands: Vec<(u64, usize, usize)> = Vec::new();
        for l in 0..self.cfg.n_layer {
            for e in 0..N_EXPERTS {
                let cnt = self.expert_hits_hist[l][e];
                if cnt > 0 && cache.meta[l][e].slot == -1 {
                    cands.push((cnt, l, e));
                }
            }
        }
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let mut promoted = 0usize;
        for &(_cnt, l, e) in &cands {
            let layer = &self.layers[l];
            if cache.promote_sync(l, e, layer.gate_up_exps.ptr, layer.down_exps.ptr) {
                promoted += 1;
            } else {
                // Pool might be full for one qtype, keep checking other layers
            }
        }
        if promoted > 0 {
            self.slot_table_dirty = true;
            self.sync_slot_table_if_dirty();
        }
    }

    /// Standard batched forward pass (B = 1..max_batch). Used for prefill, validation & MTP verification.
    pub fn forward(&mut self, tokens: &[i32], start_pos: usize, compute_logits: bool) -> Result<&[f32]> {
        let batch = tokens.len();
        assert!(batch >= 1 && batch <= self.max_batch);
        let n_embd = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let hc_dim = hc * n_embd;
        let hc_lr = self.cfg.hc_low_rank;
        let eps = self.cfg.rms_eps;
        let st = self.stream;

        // 1. Prepare positions, dequantized token embeddings, and PLE Engram embeddings on CPU
        {
            let pos_s = self.h_positions.as_i32_mut(batch);
            for b in 0..batch {
                pos_s[b] = (start_pos + b) as i32;
            }
        }
        for b in 0..batch {
            let dst = unsafe {
                std::slice::from_raw_parts_mut((self.h_tok_emb.ptr as *mut f32).add(b * n_embd), n_embd)
            };
            if let Some(vis_vec) = self.vis_overrides.get(&(start_pos + b)) {
                if vis_vec.len() == n_embd {
                    dst.copy_from_slice(vis_vec);
                } else {
                    self.dequant_token_row(tokens[b], dst);
                }
            } else {
                self.dequant_token_row(tokens[b], dst);
            }
        }
        if self.engram.is_some() {
            for b in 0..batch {
                let p = (start_pos + b) as isize;
                let prev1 = self.hist_token_at(p - 1, tokens, start_pos);
                let prev2 = self.hist_token_at(p - 2, tokens, start_pos);
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((self.h_ple_emb.ptr as *mut f32).add(b * n_embd), n_embd)
                };
                self.engram.as_mut().unwrap().lookup_token(tokens[b], prev1, prev2, dst);
            }
        }

        // Record tokens in history
        if self.token_history.len() < start_pos + batch {
            self.token_history.resize(start_pos + batch, -1);
        }
        for b in 0..batch {
            self.token_history[start_pos + b] = tokens[b];
        }

        unsafe {
            fg_cuda_memcpy_h2d_async(self.d_positions.ptr, self.h_positions.ptr as *const c_void, batch * 4, st);
            fg_cuda_memcpy_h2d_async(self.d_tok_emb.ptr, self.h_tok_emb.ptr as *const c_void, batch * n_embd * 4, st);
            if self.engram.is_some() {
                fg_cuda_memcpy_h2d_async(self.d_ple_emb.ptr, self.h_ple_emb.ptr as *const c_void, batch * n_embd * 4, st);
            }
            fq_cuda_hc_init(self.d_tok_emb.as_f32(), self.d_res_hc.as_f32(), n_embd as i32, hc as i32, batch as i32, st);
        }

        if let Some(cache) = &mut self.expert_cache {
            cache.on_token_step();
        }

        for l in 0..self.cfg.n_layer {
            let layer = &self.layers[l];

            // Optional PLE / Engram fusion on blk.1
            if let Some(ple) = &layer.ple {
                unsafe {
                    fg_cuda_gemv(ple.ple_key.qtype, ple.ple_key.buf.ptr, self.d_ple_emb.as_f32(), self.d_ple_key.as_f32(), ple.ple_key.out_dim, ple.ple_key.in_dim, batch as i32, st);
                    fg_cuda_gemv(ple.ple_value.qtype, ple.ple_value.buf.ptr, self.d_ple_emb.as_f32(), self.d_ple_val.as_f32(), ple.ple_value.out_dim, ple.ple_value.in_dim, batch as i32, st);
                    fq_cuda_ple_gate_and_norm(
                        self.d_ple_key.as_f32(), self.d_ple_val.as_f32(), self.d_res_hc.as_f32(),
                        ple.ple_norm_key.as_f32(), ple.ple_norm_query.as_f32(), ple.ple_norm_conv.as_f32(),
                        self.d_ple_gated.as_f32(), self.d_ple_nc.as_f32(),
                        n_embd as i32, hc as i32, batch as i32, eps, st,
                    );
                    fq_cuda_ple_dilated_conv_add(
                        self.d_ple_nc.as_f32(), self.d_ple_gated.as_f32(), ple.ple_conv1d.ptr,
                        ple.ple_conv_hist.as_f32(), self.d_res_hc.as_f32(),
                        hc_dim as i32, batch as i32, 1, st,
                    );
                }
            }

            // 1. Attention Hyper-Connection Mix
            unsafe {
                fq_cuda_hc_group_rmsnorm(self.d_res_hc.as_f32(), layer.hc_attn_norm.as_f32(), self.d_hc_xn.as_f32(), n_embd as i32, hc as i32, batch as i32, eps, st);
                fg_cuda_gemv(layer.hc_attn_down_inject.qtype, layer.hc_attn_down_inject.buf.ptr, self.d_hc_xn.as_f32(), self.d_hc_lo_inj.as_f32(), layer.hc_attn_down_inject.out_dim, layer.hc_attn_down_inject.in_dim, batch as i32, st);
                fq_cuda_hc_down_silu_split(self.d_hc_lo_inj.as_f32(), self.d_hc_lo.as_f32(), self.d_hc_inject.as_f32(), hc_lr as i32, hc as i32, batch as i32, st);
                fg_cuda_gemv(layer.hc_attn_up.qtype, layer.hc_attn_up.buf.ptr, self.d_hc_lo.as_f32(), self.d_hc_gate.as_f32(), layer.hc_attn_up.out_dim, layer.hc_attn_up.in_dim, batch as i32, st);
                fq_cuda_hc_pre_gated(self.d_hc_xn.as_f32(), self.d_hc_gate.as_f32(), self.d_cur.as_f32(), n_embd as i32, hc as i32, batch as i32, st);
                if let Some(tap_idx) = [19usize, 23, 27, 31, 35].iter().position(|&tl| tl == l) {
                    let dst = (self.d_aux_hidden.ptr as *mut u8).add(tap_idx * batch * n_embd * 4) as *mut c_void;
                    fg_cuda_memcpy_d2d_async(dst, self.d_cur.ptr, batch * n_embd * 4, st);
                }
            }

            // 2. Token Mixer (GDN or QSA)
            match &layer.attn {
                AttnBranch::Gdn(gdn) => unsafe {
                    fg_cuda_gemv(gdn.attn_qkv_gate.qtype, gdn.attn_qkv_gate.buf.ptr, self.d_cur.as_f32(), self.d_qkvz.as_f32(), gdn.attn_qkv_gate.out_dim, gdn.attn_qkv_gate.in_dim, batch as i32, st);
                    fg_cuda_gemv(gdn.ssm_beta_alpha.qtype, gdn.ssm_beta_alpha.buf.ptr, self.d_cur.as_f32(), self.d_ba.as_f32(), gdn.ssm_beta_alpha.out_dim, gdn.ssm_beta_alpha.in_dim, batch as i32, st);
                    fq_cuda_gdn_forward(
                        self.d_qkvz.as_f32(), self.d_ba.as_f32(),
                        gdn.ssm_conv1d.as_f32(), gdn.ssm_dt_bias.as_f32(), gdn.ssm_a.as_f32(), gdn.ssm_norm.as_f32(),
                        gdn.conv_hist.as_f32(), gdn.ssm_state.as_f32(),
                        self.d_gdn_q.as_f32(), self.d_gdn_k.as_f32(), self.d_gdn_v.as_f32(),
                        self.d_gdn_beta.as_f32(), self.d_gdn_g.as_f32(), self.d_gdn_out.as_f32(), self.d_gdn_final.as_f32(),
                        batch as i32, eps, 1, st,
                    );
                    fg_cuda_gemv(gdn.ssm_out.qtype, gdn.ssm_out.buf.ptr, self.d_gdn_final.as_f32(), self.d_proj.as_f32(), gdn.ssm_out.out_dim, gdn.ssm_out.in_dim, batch as i32, st);
                },
                AttnBranch::Qsa(qsa) => unsafe {
                    fg_cuda_gemv(qsa.attn_q.qtype, qsa.attn_q.buf.ptr, self.d_cur.as_f32(), self.d_qsa_qfull.as_f32(), qsa.attn_q.out_dim, qsa.attn_q.in_dim, batch as i32, st);
                    fg_cuda_gemv(qsa.attn_k.qtype, qsa.attn_k.buf.ptr, self.d_cur.as_f32(), self.d_qsa_k.as_f32(), qsa.attn_k.out_dim, qsa.attn_k.in_dim, batch as i32, st);
                    fg_cuda_gemv(qsa.attn_v.qtype, qsa.attn_v.buf.ptr, self.d_cur.as_f32(), self.d_qsa_v.as_f32(), qsa.attn_v.out_dim, qsa.attn_v.in_dim, batch as i32, st);
                    fg_cuda_gemv(qsa.idx_q_proj.qtype, qsa.idx_q_proj.buf.ptr, self.d_cur.as_f32(), self.d_idx_q.as_f32(), qsa.idx_q_proj.out_dim, qsa.idx_q_proj.in_dim, batch as i32, st);
                    fg_cuda_gemv(qsa.idx_k_proj.qtype, qsa.idx_k_proj.buf.ptr, self.d_cur.as_f32(), self.d_idx_k.as_f32(), qsa.idx_k_proj.out_dim, qsa.idx_k_proj.in_dim, batch as i32, st);

                    fq_cuda_qsa_q_norm_rope_split(
                        self.d_qsa_qfull.as_f32(), qsa.attn_q_norm.as_f32(), self.d_positions.as_i32(),
                        self.d_qsa_q.as_f32(), self.d_qsa_gate.as_f32(),
                        self.cfg.n_head as i32, self.cfg.head_dim as i32, self.cfg.rope_dims as i32,
                        batch as i32, eps, self.cfg.rope_freq_base, st,
                    );
                    fq_cuda_qsa_kv_store_q8(
                        self.d_qsa_k.as_f32(), self.d_qsa_v.as_f32(), qsa.attn_k_norm.as_f32(), self.d_positions.as_i32(),
                        qsa.k_cache.ptr, qsa.v_cache.ptr,
                        self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.cfg.rope_dims as i32,
                        self.cfg.max_ctx as i32, batch as i32, eps, self.cfg.rope_freq_base, st,
                    );
                    fq_cuda_qsa_indexer_and_attn(
                        self.d_qsa_q.as_f32(), self.d_qsa_gate.as_f32(),
                        qsa.k_cache.ptr, qsa.v_cache.ptr,
                        self.d_idx_q.as_f32(), self.d_idx_k.as_f32(),
                        qsa.idx_q_norm.as_f32(), qsa.idx_k_norm.as_f32(),
                        qsa.idx_k_raw_cache.ptr, qsa.idx_k_pool_cache.ptr,
                        self.d_positions.as_i32(), self.d_attn_out.as_f32(),
                        self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.cfg.rope_dims as i32,
                        self.cfg.max_ctx as i32, (self.cfg.indexer_top_k / self.cfg.compress_ratio) as i32,
                        batch as i32, eps, self.cfg.rope_freq_base, st,
                    );
                    fg_cuda_gemv(qsa.attn_output.qtype, qsa.attn_output.buf.ptr, self.d_attn_out.as_f32(), self.d_proj.as_f32(), qsa.attn_output.out_dim, qsa.attn_output.in_dim, batch as i32, st);
                },
            }

            // 3. Attention HC Combine + FFN HC Mix
            unsafe {
                fq_cuda_hc_combine(self.d_res_hc.as_f32(), self.d_proj.as_f32(), self.d_hc_inject.as_f32(), n_embd as i32, hc as i32, batch as i32, st);

                fq_cuda_hc_group_rmsnorm(self.d_res_hc.as_f32(), layer.hc_ffn_norm.as_f32(), self.d_hc_xn.as_f32(), n_embd as i32, hc as i32, batch as i32, eps, st);
                fg_cuda_gemv(layer.hc_ffn_down_inject.qtype, layer.hc_ffn_down_inject.buf.ptr, self.d_hc_xn.as_f32(), self.d_hc_lo_inj.as_f32(), layer.hc_ffn_down_inject.out_dim, layer.hc_ffn_down_inject.in_dim, batch as i32, st);
                fq_cuda_hc_down_silu_split(self.d_hc_lo_inj.as_f32(), self.d_hc_lo.as_f32(), self.d_hc_inject.as_f32(), hc_lr as i32, hc as i32, batch as i32, st);
                fg_cuda_gemv(layer.hc_ffn_up.qtype, layer.hc_ffn_up.buf.ptr, self.d_hc_lo.as_f32(), self.d_hc_gate.as_f32(), layer.hc_ffn_up.out_dim, layer.hc_ffn_up.in_dim, batch as i32, st);
                fq_cuda_hc_pre_gated(self.d_hc_xn.as_f32(), self.d_hc_gate.as_f32(), self.d_cur.as_f32(), n_embd as i32, hc as i32, batch as i32, st);
                if let Some(tap_idx) = [19usize, 23, 27, 31, 35].iter().position(|&tl| tl == l) {
                    let dst = (self.d_aux_hidden.ptr as *mut u8).add(tap_idx * batch * n_embd * 4) as *mut c_void;
                    fg_cuda_memcpy_d2d_async(dst, self.d_cur.ptr, batch * n_embd * 4, st);
                }
            }

            // 4. Router + Shared Expert (GPU) + Hot/Cold MoE Hybrid Split
            unsafe {
                fg_cuda_gemv(layer.router_w.qtype, layer.router_w.buf.ptr, self.d_cur.as_f32(), self.d_router_logits.as_f32(), layer.router_w.out_dim, layer.router_w.in_dim, batch as i32, st);
                fq_cuda_router_top8_256(self.d_router_logits.as_f32(), self.d_exp_ids.as_i32(), self.d_exp_weights.as_f32(), batch as i32, st);

                // Copy routing decisions + x_in to host pinned memory
                fg_cuda_memcpy_d2h_async(self.h_exp_ids.ptr as *mut c_void, self.d_exp_ids.ptr, batch * 8 * 4, st);
                fg_cuda_memcpy_d2h_async(self.h_exp_weights.ptr as *mut c_void, self.d_exp_weights.ptr, batch * 8 * 4, st);
                fg_cuda_memcpy_d2h_async(self.h_moe_in.ptr as *mut c_void, self.d_cur.ptr, batch * n_embd * 4, st);

                // Shared expert runs on GPU right before sync
                fq_cuda_shexp_gate_scalar(layer.shexp_gate_inp.as_f32(), self.d_cur.as_f32(), self.d_shexp_g.as_f32(), n_embd as i32, batch as i32, st);
                fq_cuda_shexp_gate_up_silu_q4k(layer.shexp_gate.buf.ptr, layer.shexp_up.buf.ptr, self.d_cur.as_f32(), self.d_shexp_mid.as_f32(), self.cfg.n_ff_shexp as i32, n_embd as i32, batch as i32, st);
                fg_cuda_gemv(layer.shexp_down.qtype, layer.shexp_down.buf.ptr, self.d_shexp_mid.as_f32(), self.d_shexp_out.as_f32(), layer.shexp_down.out_dim, layer.shexp_down.in_dim, batch as i32, st);

                fg_cuda_stream_sync(st);
            }

            let n_exp_tot = batch * 8;
            let mut cold_ids = [0i32; 64 * 8];
            let (n_hot, n_cold, promo_eid) = {
                let ids = self.h_exp_ids.as_i32_slice(n_exp_tot);
                for &eid in ids {
                    if eid >= 0 && (eid as usize) < N_EXPERTS {
                        self.expert_hits_hist[l][eid as usize] += 1;
                    }
                }
                if let Some(cache) = &mut self.expert_cache {
                    let hot_s = self.h_hot_slots.as_i32_mut(n_exp_tot);
                    cache.partition_and_score(l, ids, hot_s, &mut cold_ids[..n_exp_tot])
                } else {
                    cold_ids[..n_exp_tot].copy_from_slice(ids);
                    (0, n_exp_tot, None)
                }
            };

            // Launch GPU hot experts FIRST so GPU and CPU overlap!
            if n_hot > 0 {
                let pool = self.expert_cache.as_ref().unwrap().pool_for_layer(l);
                unsafe {
                    fg_cuda_memcpy_h2d_async(self.d_hot_slots.ptr, self.h_hot_slots.ptr as *const c_void, n_exp_tot * 4, st);
                    fq_cuda_moe_hot_experts(
                        pool.vram_gate_up.ptr, pool.gate_up_stride,
                        pool.vram_down.ptr, pool.down_stride, pool.qtype,
                        self.d_cur.as_f32(), self.d_hot_slots.as_i32(), self.d_exp_weights.as_f32(),
                        self.d_hot_mid.as_f32(), self.d_moe_hot.as_f32(),
                        n_embd as i32, self.cfg.n_ff_exp as i32, batch as i32, st,
                    );
                }
            }

            // Execute cold experts on 6C Zen 3 AVX2 in parallel with GPU!
            if n_cold > 0 {
                unsafe {
                    fg_cpu_moe_forward(
                        layer.gate_up_exps.ptr, layer.gate_up_exp_bytes,
                        layer.down_exps.ptr, layer.down_exp_bytes, layer.down_qtype,
                        self.h_moe_in.ptr as *const f32,
                        cold_ids.as_ptr(),
                        self.h_exp_weights.ptr as *const f32,
                        self.h_moe_cold.ptr as *mut f32,
                        batch as i32, n_embd as i32, self.cfg.n_ff_exp as i32,
                    );
                    fg_cuda_memcpy_h2d_async(self.d_moe_cold.ptr, self.h_moe_cold.ptr as *const c_void, batch * n_embd * 4, st);
                }
            }

            // Async PCIe DMA promotion of top cold miss
            if let (Some(cache), Some(eid)) = (&mut self.expert_cache, promo_eid) {
                if cache.try_promote_async(l, eid, layer.gate_up_exps.ptr, layer.down_exps.ptr) {
                    self.slot_table_dirty = true;
                }
            }

            // Merge Hot + Cold + Gated Shared Expert + FFN HC Combine!
            unsafe {
                fq_cuda_merge_moe_hc_combine(
                    self.d_res_hc.as_f32(),
                    self.d_shexp_out.as_f32(), self.d_shexp_g.as_f32(),
                    self.d_moe_hot.as_f32(), self.d_moe_cold.as_f32(),
                    self.d_hc_inject.as_f32(),
                    n_embd as i32, hc as i32, batch as i32,
                    if n_hot > 0 { 1 } else { 0 },
                    if n_cold > 0 { 1 } else { 0 },
                    st,
                );
            }
        }

        if compute_logits {
            unsafe {
                // Final HC head mixer (no separate output_norm in qwen4exp!)
                fq_cuda_hc_group_rmsnorm(self.d_res_hc.as_f32(), self.output_hc_norm.as_f32(), self.d_hc_xn.as_f32(), n_embd as i32, hc as i32, batch as i32, eps, st);
                fg_cuda_gemv(self.output_hc_down.qtype, self.output_hc_down.buf.ptr, self.d_hc_xn.as_f32(), self.d_hc_lo_inj.as_f32(), self.output_hc_down.out_dim, self.output_hc_down.in_dim, batch as i32, st);
                fq_cuda_hc_down_silu_split(self.d_hc_lo_inj.as_f32(), self.d_hc_lo.as_f32(), std::ptr::null_mut(), hc_lr as i32, hc as i32, batch as i32, st);
                fg_cuda_gemv(self.output_hc_up.qtype, self.output_hc_up.buf.ptr, self.d_hc_lo.as_f32(), self.d_hc_gate.as_f32(), self.output_hc_up.out_dim, self.output_hc_up.in_dim, batch as i32, st);
                fq_cuda_hc_pre_gated(self.d_hc_xn.as_f32(), self.d_hc_gate.as_f32(), self.d_cur.as_f32(), n_embd as i32, hc as i32, batch as i32, st);

                // Compute logits for last token in batch (or all if needed — here last token for prefill, all for B=1)
                let last_off = (batch - 1) * n_embd;
                fg_cuda_gemv(
                    self.output_w.qtype, self.output_w.buf.ptr,
                    self.d_cur.as_f32().add(last_off), self.d_logits.as_f32(),
                    self.output_w.out_dim, self.output_w.in_dim, 1, st,
                );
                if let Some(ref lora) = self.lm_head_lora {
                    fq_cuda_lm_head_lora_r1(
                        self.d_cur.as_f32().add(last_off),
                        lora.d_lora_a.as_f32(),
                        lora.d_lora_b.as_f32(),
                        lora.d_dot_scratch.as_f32(),
                        self.d_logits.as_f32(),
                        self.cfg.n_embd as i32,
                        self.cfg.n_vocab as i32,
                        1,
                        lora.scale,
                        st,
                    );
                }
                fg_cuda_memcpy_d2h_async(self.h_logits.ptr as *mut c_void, self.d_logits.ptr, self.cfg.n_vocab * 4, st);
                fg_cuda_stream_sync(st);
            }
            Ok(self.h_logits.as_f32_slice(self.cfg.n_vocab))
        } else {
            unsafe { fg_cuda_stream_sync(st) };
            Ok(&[])
        }
    }

    /// Capture Full-Model 40-Layer Doorbell CUDA Graph (`~10 us` launch, ZERO per-layer WDDM sync!).
    fn capture_doorbell_graph(&mut self) {
        if !self.graph_doorbell.is_null() {
            unsafe { fg_cuda_graph_destroy(self.graph_doorbell) };
            self.graph_doorbell = std::ptr::null_mut();
        }
        let n_embd = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let hc_dim = hc * n_embd;
        let hc_lr = self.cfg.hc_low_rank;
        let eps = self.cfg.rms_eps;
        let st = self.stream;

        unsafe {
            fg_cuda_stream_sync(st);
            fg_cuda_graph_begin_capture(st);

            let d_ctrl_ptr = std::ptr::addr_of!((*self.d_step_in).ctrl) as *const c_void;
            let d_pos_ptr = std::ptr::addr_of!((*self.d_step_in).pos) as *const i32;
            let d_out_tok_ptr = std::ptr::addr_of_mut!((*self.d_step_in).out_tok) as *mut i32;
            let d_ple_ready_ptr = std::ptr::addr_of!((*self.d_step_in).ple_ready) as *const c_void;
            let d_tok_emb_ptr = std::ptr::addr_of!((*self.d_step_in).tok_emb) as *const f32;
            let d_ple_emb_ptr = std::ptr::addr_of!((*self.d_step_in).ple_emb) as *const f32;

            fq_cuda_hc_init(d_tok_emb_ptr, self.d_res_hc.as_f32(), n_embd as i32, hc as i32, 1, st);

            for l in 0..self.cfg.n_layer {
                let layer = &self.layers[l];

                if let Some(ple) = &layer.ple {
                    // Wait for CPU parallel QD16 Engram lookup (overlapped with Layer 0 -> 0 us wait!)
                    fq_cuda_wait_ple_ready(d_ctrl_ptr, d_ple_ready_ptr, st);
                    fq_cuda_quantize_q81(d_ple_emb_ptr, self.d_cur_q81.ptr, n_embd as i32, 1, st);
                    gemv_preq(&ple.ple_key, d_ple_emb_ptr, self.d_cur_q81.ptr, self.d_ple_key.as_f32(), 1, st);
                    gemv_preq(&ple.ple_value, d_ple_emb_ptr, self.d_cur_q81.ptr, self.d_ple_val.as_f32(), 1, st);
                    fq_cuda_ple_gate_and_norm(
                        self.d_ple_key.as_f32(), self.d_ple_val.as_f32(), self.d_res_hc.as_f32(),
                        ple.ple_norm_key.as_f32(), ple.ple_norm_query.as_f32(), ple.ple_norm_conv.as_f32(),
                        self.d_ple_gated.as_f32(), self.d_ple_nc.as_f32(),
                        n_embd as i32, hc as i32, 1, eps, st,
                    );
                    fq_cuda_ple_dilated_conv_add(
                        self.d_ple_nc.as_f32(), self.d_ple_gated.as_f32(), ple.ple_conv1d.ptr,
                        ple.ple_conv_hist.as_f32(), self.d_res_hc.as_f32(),
                        hc_dim as i32, 1, 1, st,
                    );
                }

                // Attn HC Mix (Fused Q8_0 __dp4a!)
                fq_cuda_hc_mix_fused_q80_b1(
                    self.d_res_hc.as_f32(), layer.hc_attn_norm.as_f32(),
                    layer.hc_attn_down_inject.buf.ptr, layer.hc_attn_down_inject.out_dim,
                    layer.hc_attn_up.buf.ptr,
                    self.d_hc_xn.as_f32(), self.d_hc_lo.as_f32(), self.d_hc_inject.as_f32(), self.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, eps, st,
                );
                fq_cuda_quantize_q81(self.d_cur.as_f32(), self.d_cur_q81.ptr, n_embd as i32, 1, st);

                // Token Mixer
                match &layer.attn {
                    AttnBranch::Gdn(gdn) => {
                        gemv_preq(&gdn.attn_qkv_gate, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_qkvz.as_f32(), 1, st);
                        gemv_preq(&gdn.ssm_beta_alpha, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_ba.as_f32(), 1, st);
                        fq_cuda_gdn_forward(
                            self.d_qkvz.as_f32(), self.d_ba.as_f32(),
                            gdn.ssm_conv1d.as_f32(), gdn.ssm_dt_bias.as_f32(), gdn.ssm_a.as_f32(), gdn.ssm_norm.as_f32(),
                            gdn.conv_hist.as_f32(), gdn.ssm_state.as_f32(),
                            self.d_gdn_q.as_f32(), self.d_gdn_k.as_f32(), self.d_gdn_v.as_f32(),
                            self.d_gdn_beta.as_f32(), self.d_gdn_g.as_f32(), self.d_gdn_out.as_f32(), self.d_gdn_final.as_f32(),
                            1, eps, 1, st,
                        );
                        fg_cuda_gemv(gdn.ssm_out.qtype, gdn.ssm_out.buf.ptr, self.d_gdn_final.as_f32(), self.d_proj.as_f32(), gdn.ssm_out.out_dim, gdn.ssm_out.in_dim, 1, st);
                    }
                    AttnBranch::Qsa(qsa) => {
                        gemv_preq(&qsa.attn_q, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_qsa_qfull.as_f32(), 1, st);
                        gemv_preq(&qsa.attn_k, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_qsa_k.as_f32(), 1, st);
                        gemv_preq(&qsa.attn_v, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_qsa_v.as_f32(), 1, st);
                        gemv_preq(&qsa.idx_q_proj, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_idx_q.as_f32(), 1, st);
                        gemv_preq(&qsa.idx_k_proj, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_idx_k.as_f32(), 1, st);

                        fq_cuda_qsa_q_norm_rope_split(
                            self.d_qsa_qfull.as_f32(), qsa.attn_q_norm.as_f32(), d_pos_ptr,
                            self.d_qsa_q.as_f32(), self.d_qsa_gate.as_f32(),
                            self.cfg.n_head as i32, self.cfg.head_dim as i32, self.cfg.rope_dims as i32,
                            1, eps, self.cfg.rope_freq_base, st,
                        );
                        fq_cuda_qsa_kv_store_q8(
                            self.d_qsa_k.as_f32(), self.d_qsa_v.as_f32(), qsa.attn_k_norm.as_f32(), d_pos_ptr,
                            qsa.k_cache.ptr, qsa.v_cache.ptr,
                            self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.cfg.rope_dims as i32,
                            self.cfg.max_ctx as i32, 1, eps, self.cfg.rope_freq_base, st,
                        );
                        fq_cuda_qsa_indexer_and_attn(
                            self.d_qsa_q.as_f32(), self.d_qsa_gate.as_f32(),
                            qsa.k_cache.ptr, qsa.v_cache.ptr,
                            self.d_idx_q.as_f32(), self.d_idx_k.as_f32(),
                            qsa.idx_q_norm.as_f32(), qsa.idx_k_norm.as_f32(),
                            qsa.idx_k_raw_cache.ptr, qsa.idx_k_pool_cache.ptr,
                            d_pos_ptr, self.d_attn_out.as_f32(),
                            self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.cfg.rope_dims as i32,
                            self.cfg.max_ctx as i32, (self.cfg.indexer_top_k / self.cfg.compress_ratio) as i32,
                            1, eps, self.cfg.rope_freq_base, st,
                        );
                        fg_cuda_gemv(qsa.attn_output.qtype, qsa.attn_output.buf.ptr, self.d_attn_out.as_f32(), self.d_proj.as_f32(), qsa.attn_output.out_dim, qsa.attn_output.in_dim, 1, st);
                    }
                }

                // Attn HC Combine + FFN HC Mix (Fused Q8_0 __dp4a!)
                fq_cuda_hc_combine(self.d_res_hc.as_f32(), self.d_proj.as_f32(), self.d_hc_inject.as_f32(), n_embd as i32, hc as i32, 1, st);

                fq_cuda_hc_mix_fused_q80_b1(
                    self.d_res_hc.as_f32(), layer.hc_ffn_norm.as_f32(),
                    layer.hc_ffn_down_inject.buf.ptr, layer.hc_ffn_down_inject.out_dim,
                    layer.hc_ffn_up.buf.ptr,
                    self.d_hc_xn.as_f32(), self.d_hc_lo.as_f32(), self.d_hc_inject.as_f32(), self.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, eps, st,
                );
                fq_cuda_quantize_q81(self.d_cur.as_f32(), self.d_cur_q81.ptr, n_embd as i32, 1, st);

                // Router + Doorbell Dispatch (wakes 6C Zen 3 immediately!)
                let d_db_layer = self.d_doorbell.add(l * self.doorbell_stride) as *mut c_void;
                let slot_row = self.d_slot_table.as_i32().add(l * N_EXPERTS);
                gemv_preq(&layer.router_w, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_router_logits.as_f32(), 1, st);
                fq_cuda_router_doorbell_256(
                    self.d_router_logits.as_f32(), slot_row, self.d_cur.as_f32(),
                    self.d_hot_slots.as_i32(), self.d_exp_weights.as_f32(),
                    d_db_layer, d_ctrl_ptr, n_embd as i32, st,
                );

                // GPU computes Shared Expert + Hot VRAM Experts in parallel with CPU cold experts!
                fq_cuda_shexp_gate_scalar(layer.shexp_gate_inp.as_f32(), self.d_cur.as_f32(), self.d_shexp_g.as_f32(), n_embd as i32, 1, st);
                fq_cuda_shexp_gate_up_silu_q4k_q81(layer.shexp_gate.buf.ptr, layer.shexp_up.buf.ptr, self.d_cur_q81.ptr, self.d_shexp_mid.as_f32(), self.cfg.n_ff_shexp as i32, n_embd as i32, 1, st);
                fg_cuda_gemv(layer.shexp_down.qtype, layer.shexp_down.buf.ptr, self.d_shexp_mid.as_f32(), self.d_shexp_out.as_f32(), layer.shexp_down.out_dim, layer.shexp_down.in_dim, 1, st);

                if let Some(cache) = &self.expert_cache {
                    let pool = cache.pool_for_layer(l);
                    fq_cuda_moe_hot_experts_q81(
                        pool.vram_gate_up.ptr, pool.gate_up_stride,
                        pool.vram_down.ptr, pool.down_stride, pool.qtype,
                        self.d_cur_q81.ptr, self.d_hot_slots.as_i32(), self.d_exp_weights.as_f32(),
                        self.d_hot_mid.as_f32(), self.d_moe_hot.as_f32(),
                        n_embd as i32, self.cfg.n_ff_exp as i32, 1, st,
                    );
                }

                // Wait for CPU cold experts (if any) + merge + HC combine!
                fq_cuda_merge_moe_doorbell_hc_combine(
                    self.d_res_hc.as_f32(),
                    self.d_shexp_out.as_f32(), self.d_shexp_g.as_f32(),
                    self.d_moe_hot.as_f32(), d_db_layer, self.d_hc_inject.as_f32(),
                    n_embd as i32, hc as i32, d_ctrl_ptr, st,
                );
            }

            // Final HC head mixer (Fused Q8_0) + LM Head + In-Graph GPU Min-P/Gumbel-Max Sampler!
            fq_cuda_hc_mix_fused_q80_b1(
                self.d_res_hc.as_f32(), self.output_hc_norm.as_f32(),
                self.output_hc_down.buf.ptr, self.output_hc_down.out_dim,
                self.output_hc_up.buf.ptr,
                self.d_hc_xn.as_f32(), self.d_hc_lo.as_f32(), std::ptr::null_mut(), self.d_cur.as_f32(),
                n_embd as i32, hc as i32, hc_lr as i32, eps, st,
            );

            fg_cuda_gemv(
                self.output_w.qtype, self.output_w.buf.ptr,
                self.d_cur.as_f32(), self.d_logits.as_f32(),
                self.output_w.out_dim, self.output_w.in_dim, 1, st,
            );
            if let Some(ref lora) = self.lm_head_lora {
                fq_cuda_lm_head_lora_r1(
                    self.d_cur.as_f32(),
                    lora.d_lora_a.as_f32(),
                    lora.d_lora_b.as_f32(),
                    lora.d_dot_scratch.as_f32(),
                    self.d_logits.as_f32(),
                    self.cfg.n_embd as i32,
                    self.cfg.n_vocab as i32,
                    1,
                    lora.scale,
                    st,
                );
            }
            fg_cuda_sample_gumbel(self.d_logits.as_f32(), d_ctrl_ptr, d_out_tok_ptr, self.cfg.n_vocab as i32, st);

            self.graph_doorbell = fg_cuda_graph_end_capture(st);
            if self.graph_doorbell.is_null() {
                panic!("CUDA Graph capture failed for 40-layer Doorbell!");
            }
        }
    }

    /// Ultra-fast Single-Submission 40-Layer Doorbell + CUDA Graph B=1 Decode!
    pub fn forward_doorbell_b1(&mut self, token: i32, pos: usize, temperature: f32, top_k: i32, min_p: f32) -> i32 {
        self.sync_slot_table_if_dirty();
        if self.graph_doorbell.is_null() {
            self.capture_doorbell_graph();
        }

        // Update token history & compute Engram + token_embd on CPU (~1 us!)
        let prev1 = if pos >= 1 && pos - 1 < self.token_history.len() { self.token_history[pos - 1] } else { -1 };
        let prev2 = if pos >= 2 && pos - 2 < self.token_history.len() { self.token_history[pos - 2] } else { -1 };
        if self.token_history.len() <= pos {
            self.token_history.resize(pos + 1, -1);
        }
        self.token_history[pos] = token;

        self.doorbell_seq = self.doorbell_seq.wrapping_add(1).max(1);
        let seq = self.doorbell_seq;

        // Xorshift64 RNG seed
        let mut x = self.rng_state;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.rng_state = x;
        let rng_seed = (x ^ (x >> 32)) as u32;
        let samp_ctrl = pack_sampler_ctrl(min_p, top_k);

        // 1. Dequantize token_embd[tok] (0.3 us!) & LAUNCH 40-Layer CUDA Graph IMMEDIATELY!
        unsafe {
            let sin = &mut *self.h_step_in;
            sin.ctrl[0] = seq;
            sin.ctrl[1] = temperature.to_bits();
            sin.ctrl[2] = rng_seed;
            sin.ctrl[3] = samp_ctrl;
            sin.pos = pos as i32;
            let tid = (token.max(0) as usize).min(self.cfg.n_vocab - 1);
            let row_ptr = self.token_embd_ram.ptr.add(tid * self.token_embd_row_bytes);
            fg_cpu_dequant_q4k_row(row_ptr, sin.tok_emb.as_mut_ptr(), self.cfg.n_embd as i32);
        }

        if let Some(cache) = &mut self.expert_cache {
            cache.on_token_step();
        }

        let t_db = Instant::now();
        unsafe {
            fg_cuda_graph_launch(self.graph_doorbell, self.stream);
        }

        // 2. Run parallel QD16 NVMe Engram lookup WHILE RTX 4060 executes Layer 0 (~0 ms GPU stall!)
        let t_eng = Instant::now();
        unsafe {
            let sin = &mut *self.h_step_in;
            if let Some(eng) = &mut self.engram {
                eng.lookup_token(token, prev1, prev2, &mut sin.ple_emb);
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            std::ptr::write_volatile(&mut sin.ple_ready, seq);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        }
        self.prof_engram_us += t_eng.elapsed().as_secs_f64() * 1e6;

        // 3. Co-execute cold experts across all 40 layers in true hardware parallel with RTX 4060!
        //    Pick at most ONE best promotion candidate and launch it AFTER layer 39 (overlaps LM Head!).
        let mut step_cold = 0u64;
        let mut best_promo: Option<(usize, usize, f32)> = None;
        for l in 0..self.cfg.n_layer {
            let layer = &self.layers[l];
            let mut n_hot = 0i32;
            let mut n_cold = 0i32;
            let mut all_eids = [-1i32; 8];
            let mut wait_us = 0.0f64;
            let mut work_us = 0.0f64;
            unsafe {
                let h_db_layer = self.h_doorbell.add(l * self.doorbell_stride) as *mut c_void;
                fg_cpu_doorbell_run_layer(
                    h_db_layer, seq,
                    layer.gate_up_exps.ptr, layer.gate_up_exp_bytes,
                    layer.down_exps.ptr, layer.down_exp_bytes, layer.down_qtype,
                    self.cfg.n_embd as i32, self.cfg.n_ff_exp as i32,
                    &mut n_hot, &mut n_cold, all_eids.as_mut_ptr(),
                    &mut wait_us, &mut work_us,
                );
            }
            self.prof_cpu_wait_us += wait_us;
            self.prof_cpu_work_us += work_us;
            step_cold += n_cold as u64;
            if let Some(cache) = &mut self.expert_cache {
                if cache.poll_pending_promo() {
                    self.slot_table_dirty = true;
                }
                if let Some(miss_eid) = cache.record_doorbell_routing(l, &all_eids) {
                    if cache.has_free_slots_for_layer(l) {
                        // Fill empty VRAM slots aggressively during cold startup!
                        let _ = cache.try_promote_async(l, miss_eid, layer.gate_up_exps.ptr, layer.down_exps.ptr);
                    } else {
                        let sc = cache.meta[l][miss_eid].score;
                        if best_promo.map_or(true, |(_, _, bsc)| sc > bsc) {
                            best_promo = Some((l, miss_eid, sc));
                        }
                    }
                }
            }
        }
        self.prof_doorbell_us += t_db.elapsed().as_secs_f64() * 1e6;

        // 4. Overlap 1 async PCIe promotion with GPU LM Head (398 MB Q6_K) -> FREE CPU memcpy & DMA!
        let t_tail = Instant::now();
        if let (Some(cache), Some((pl, pe, _))) = (&mut self.expert_cache, best_promo) {
            if cache.poll_pending_promo() {
                self.slot_table_dirty = true;
            }
            let layer = &self.layers[pl];
            let _ = cache.try_promote_async(pl, pe, layer.gate_up_exps.ptr, layer.down_exps.ptr);
        }

        self.prof_decode_steps += 1;
        self.prof_cold_experts += step_cold;

        let out_tok = unsafe {
            fg_cuda_stream_sync(self.stream);
            (*self.h_step_in).out_tok
        };
        if let Some(cache) = &mut self.expert_cache {
            if cache.poll_pending_promo() {
                self.slot_table_dirty = true;
            }
        }
        self.prof_tail_sync_us += t_tail.elapsed().as_secs_f64() * 1e6;
        out_tok
    }

    /// Capture Full-Model 40-Layer Batched-Doorbell CUDA Graph for MTP Speculative Verification (`batch = 2..=4`)!
    /// Leaves GDN/PLE recurrent states untouched (`commit_state = 0`) and records per-layer replay buffers + `h_trunk[0..batch]` in `d_res_hc`!
    fn capture_verify_graph(&mut self, batch: usize) {
        assert!((2..=8).contains(&batch));
        if !self.graph_verify.is_null() {
            unsafe { fg_cuda_graph_destroy(self.graph_verify) };
            self.graph_verify = std::ptr::null_mut();
            self.graph_verify_b = 0;
        }
        let b = batch as i32;
        let n_embd = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let hc_dim = hc * n_embd;
        let hc_lr = self.cfg.hc_low_rank;
        let eps = self.cfg.rms_eps;
        let st = self.stream;

        unsafe {
            fg_cuda_stream_sync(st);
            fg_cuda_graph_begin_capture(st);

            let d_seq_ptr = std::ptr::addr_of!((*self.d_verify_step).ctrl[0]) as *const c_void;
            let d_pos_ptr = std::ptr::addr_of!((*self.d_verify_step).positions) as *const i32;
            let d_ple_ready_ptr = std::ptr::addr_of!((*self.d_verify_step).ple_ready) as *const c_void;
            let d_tok_emb_ptr = std::ptr::addr_of!((*self.d_verify_step).tok_emb) as *const f32;
            let d_ple_emb_ptr = std::ptr::addr_of!((*self.d_verify_step).ple_emb) as *const f32;

            fq_cuda_hc_init(d_tok_emb_ptr, self.d_res_hc.as_f32(), n_embd as i32, hc as i32, b, st);

            for l in 0..self.cfg.n_layer {
                let layer = &self.layers[l];

                if let Some(ple) = &layer.ple {
                    fq_cuda_wait_ple_ready(d_seq_ptr, d_ple_ready_ptr, st);
                    fq_cuda_quantize_q81(d_ple_emb_ptr, self.d_cur_q81.ptr, n_embd as i32, b, st);
                    gemv_preq(&ple.ple_key, d_ple_emb_ptr, self.d_cur_q81.ptr, self.d_ple_key.as_f32(), b, st);
                    gemv_preq(&ple.ple_value, d_ple_emb_ptr, self.d_cur_q81.ptr, self.d_ple_val.as_f32(), b, st);
                    fq_cuda_ple_gate_and_norm(
                        self.d_ple_key.as_f32(), self.d_ple_val.as_f32(), self.d_res_hc.as_f32(),
                        ple.ple_norm_key.as_f32(), ple.ple_norm_query.as_f32(), ple.ple_norm_conv.as_f32(),
                        self.d_ple_gated.as_f32(), ple.saved_ple_nc.as_f32(),
                        n_embd as i32, hc as i32, b, eps, st,
                    );
                    fq_cuda_ple_dilated_conv_add(
                        ple.saved_ple_nc.as_f32(), self.d_ple_gated.as_f32(), ple.ple_conv1d.ptr,
                        ple.ple_conv_hist.as_f32(), self.d_res_hc.as_f32(),
                        hc_dim as i32, b, 0, st,
                    );
                }

                // Attn HC Mix (Fused Batched Q8_0 __dp4a!)
                fq_cuda_hc_mix_fused_q80_batch(
                    self.d_res_hc.as_f32(), layer.hc_attn_norm.as_f32(),
                    layer.hc_attn_down_inject.buf.ptr, layer.hc_attn_down_inject.out_dim,
                    layer.hc_attn_up.buf.ptr,
                    self.d_hc_xn.as_f32(), self.d_hc_lo.as_f32(), self.d_hc_inject.as_f32(), self.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, b, eps, st,
                );
                // Tap target auxiliary hidden states [19, 23, 27, 31, 35] for DFlash2!
                if let Some(tap_idx) = [19usize, 23, 27, 31, 35].iter().position(|&tl| tl == l) {
                    let dst = (self.d_aux_hidden.ptr as *mut u8).add(tap_idx * batch * n_embd * 4) as *mut c_void;
                    fg_cuda_memcpy_d2d_async(dst, self.d_cur.ptr, batch * n_embd * 4, st);
                }
                fq_cuda_quantize_q81(self.d_cur.as_f32(), self.d_cur_q81.ptr, n_embd as i32, b, st);

                // Token Mixer (GDN with commit_state=0 writing directly to per-layer saved_* buffers, or QSA!)
                match &layer.attn {
                    AttnBranch::Gdn(gdn) => {
                        gemv_preq(&gdn.attn_qkv_gate, self.d_cur.as_f32(), self.d_cur_q81.ptr, gdn.saved_qkvz.as_f32(), b, st);
                        gemv_preq(&gdn.ssm_beta_alpha, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_ba.as_f32(), b, st);
                        fq_cuda_gdn_forward(
                            gdn.saved_qkvz.as_f32(), self.d_ba.as_f32(),
                            gdn.ssm_conv1d.as_f32(), gdn.ssm_dt_bias.as_f32(), gdn.ssm_a.as_f32(), gdn.ssm_norm.as_f32(),
                            gdn.conv_hist.as_f32(), gdn.ssm_state.as_f32(),
                            self.d_gdn_q.as_f32(), gdn.saved_k.as_f32(), gdn.saved_v.as_f32(),
                            gdn.saved_beta.as_f32(), gdn.saved_g.as_f32(), self.d_gdn_out.as_f32(), self.d_gdn_final.as_f32(),
                            b, eps, 0, st,
                        );
                        fg_cuda_gemv(gdn.ssm_out.qtype, gdn.ssm_out.buf.ptr, self.d_gdn_final.as_f32(), self.d_proj.as_f32(), gdn.ssm_out.out_dim, gdn.ssm_out.in_dim, b, st);
                    }
                    AttnBranch::Qsa(qsa) => {
                        gemv_preq(&qsa.attn_q, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_qsa_qfull.as_f32(), b, st);
                        gemv_preq(&qsa.attn_k, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_qsa_k.as_f32(), b, st);
                        gemv_preq(&qsa.attn_v, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_qsa_v.as_f32(), b, st);
                        gemv_preq(&qsa.idx_q_proj, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_idx_q.as_f32(), b, st);
                        gemv_preq(&qsa.idx_k_proj, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_idx_k.as_f32(), b, st);

                        fq_cuda_qsa_q_norm_rope_split(
                            self.d_qsa_qfull.as_f32(), qsa.attn_q_norm.as_f32(), d_pos_ptr,
                            self.d_qsa_q.as_f32(), self.d_qsa_gate.as_f32(),
                            self.cfg.n_head as i32, self.cfg.head_dim as i32, self.cfg.rope_dims as i32,
                            b, eps, self.cfg.rope_freq_base, st,
                        );
                        fq_cuda_qsa_kv_store_q8(
                            self.d_qsa_k.as_f32(), self.d_qsa_v.as_f32(), qsa.attn_k_norm.as_f32(), d_pos_ptr,
                            qsa.k_cache.ptr, qsa.v_cache.ptr,
                            self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.cfg.rope_dims as i32,
                            self.cfg.max_ctx as i32, b, eps, self.cfg.rope_freq_base, st,
                        );
                        fq_cuda_qsa_indexer_and_attn(
                            self.d_qsa_q.as_f32(), self.d_qsa_gate.as_f32(),
                            qsa.k_cache.ptr, qsa.v_cache.ptr,
                            self.d_idx_q.as_f32(), self.d_idx_k.as_f32(),
                            qsa.idx_q_norm.as_f32(), qsa.idx_k_norm.as_f32(),
                            qsa.idx_k_raw_cache.ptr, qsa.idx_k_pool_cache.ptr,
                            d_pos_ptr, self.d_attn_out.as_f32(),
                            self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.cfg.rope_dims as i32,
                            self.cfg.max_ctx as i32, (self.cfg.indexer_top_k / self.cfg.compress_ratio) as i32,
                            b, eps, self.cfg.rope_freq_base, st,
                        );
                        fg_cuda_gemv(qsa.attn_output.qtype, qsa.attn_output.buf.ptr, self.d_attn_out.as_f32(), self.d_proj.as_f32(), qsa.attn_output.out_dim, qsa.attn_output.in_dim, b, st);
                    }
                }

                // Attn HC Combine + FFN HC Mix (Fused Batched Q8_0 __dp4a!)
                fq_cuda_hc_combine(self.d_res_hc.as_f32(), self.d_proj.as_f32(), self.d_hc_inject.as_f32(), n_embd as i32, hc as i32, b, st);

                fq_cuda_hc_mix_fused_q80_batch(
                    self.d_res_hc.as_f32(), layer.hc_ffn_norm.as_f32(),
                    layer.hc_ffn_down_inject.buf.ptr, layer.hc_ffn_down_inject.out_dim,
                    layer.hc_ffn_up.buf.ptr,
                    self.d_hc_xn.as_f32(), self.d_hc_lo.as_f32(), self.d_hc_inject.as_f32(), self.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, b, eps, st,
                );
                fq_cuda_quantize_q81(self.d_cur.as_f32(), self.d_cur_q81.ptr, n_embd as i32, b, st);

                // Router + Batched Doorbell Dispatch (wakes 6C Zen 3 grouped MoE immediately!)
                let d_db_layer = self.d_batch_doorbell.add(l * self.batch_doorbell_stride) as *mut c_void;
                let slot_row = self.d_slot_table.as_i32().add(l * N_EXPERTS);
                gemv_preq(&layer.router_w, self.d_cur.as_f32(), self.d_cur_q81.ptr, self.d_router_logits.as_f32(), b, st);
                fq_cuda_router_doorbell_batch_256(
                    self.d_router_logits.as_f32(), slot_row, self.d_cur.as_f32(),
                    self.d_hot_slots.as_i32(), self.d_exp_weights.as_f32(),
                    d_db_layer, d_seq_ptr, n_embd as i32, b, st,
                );

                // GPU computes Shared Expert + Hot VRAM Experts in parallel with CPU batched cold experts!
                fq_cuda_shexp_gate_scalar(layer.shexp_gate_inp.as_f32(), self.d_cur.as_f32(), self.d_shexp_g.as_f32(), n_embd as i32, b, st);
                fq_cuda_shexp_gate_up_silu_q4k_q81(layer.shexp_gate.buf.ptr, layer.shexp_up.buf.ptr, self.d_cur_q81.ptr, self.d_shexp_mid.as_f32(), self.cfg.n_ff_shexp as i32, n_embd as i32, b, st);
                fg_cuda_gemv(layer.shexp_down.qtype, layer.shexp_down.buf.ptr, self.d_shexp_mid.as_f32(), self.d_shexp_out.as_f32(), layer.shexp_down.out_dim, layer.shexp_down.in_dim, b, st);

                if let Some(cache) = &self.expert_cache {
                    let pool = cache.pool_for_layer(l);
                    fq_cuda_moe_hot_experts_q81(
                        pool.vram_gate_up.ptr, pool.gate_up_stride,
                        pool.vram_down.ptr, pool.down_stride, pool.qtype,
                        self.d_cur_q81.ptr, self.d_hot_slots.as_i32(), self.d_exp_weights.as_f32(),
                        self.d_hot_mid.as_f32(), self.d_moe_hot.as_f32(),
                        n_embd as i32, self.cfg.n_ff_exp as i32, b, st,
                    );
                }

                // Wait for CPU batched cold experts + merge + HC combine!
                fq_cuda_merge_moe_doorbell_batch_hc_combine(
                    self.d_res_hc.as_f32(),
                    self.d_shexp_out.as_f32(), self.d_shexp_g.as_f32(),
                    self.d_moe_hot.as_f32(), d_db_layer, self.d_hc_inject.as_f32(),
                    n_embd as i32, hc as i32, b, d_seq_ptr, st,
                );
            }

            // NOTE: `self.d_res_hc` now holds exact `h_trunk[0..batch]` for MTP anchor/refresh!
            // Final HC head mixer (Fused Batched Q8_0) + Weight-Reuse Batched Q6_K __dp4a LM Head!
            fq_cuda_hc_mix_fused_q80_batch(
                self.d_res_hc.as_f32(), self.output_hc_norm.as_f32(),
                self.output_hc_down.buf.ptr, self.output_hc_down.out_dim,
                self.output_hc_up.buf.ptr,
                self.d_hc_xn.as_f32(), self.d_hc_lo.as_f32(), std::ptr::null_mut(), self.d_cur.as_f32(),
                n_embd as i32, hc as i32, hc_lr as i32, b, eps, st,
            );

            fg_cuda_gemv(
                self.output_w.qtype, self.output_w.buf.ptr,
                self.d_cur.as_f32(), self.d_logits.as_f32(),
                self.output_w.out_dim, self.output_w.in_dim, b, st,
            );
            if let Some(ref lora) = self.lm_head_lora {
                fq_cuda_lm_head_lora_r1(
                    self.d_cur.as_f32(),
                    lora.d_lora_a.as_f32(),
                    lora.d_lora_b.as_f32(),
                    lora.d_dot_scratch.as_f32(),
                    self.d_logits.as_f32(),
                    self.cfg.n_embd as i32,
                    self.cfg.n_vocab as i32,
                    b,
                    lora.scale,
                    st,
                );
            }

            // In-Graph per-batch Min-P(0.05) + Temp Gumbel-Max / Argmax sampler (ZERO logits D2H!)
            for bi in 0..batch {
                let d_ctrl_bi = std::ptr::addr_of!((*self.d_verify_step).ctrl[bi]) as *const c_void;
                let d_out_bi = std::ptr::addr_of_mut!((*self.d_verify_step).out_toks[bi]) as *mut i32;
                fg_cuda_sample_gumbel(
                    self.d_logits.as_f32().add(bi * self.cfg.n_vocab),
                    d_ctrl_bi,
                    d_out_bi,
                    self.cfg.n_vocab as i32,
                    st,
                );
            }

            self.graph_verify = fg_cuda_graph_end_capture(st);
            if self.graph_verify.is_null() {
                panic!("CUDA Graph capture failed for 40-layer Batched-Doorbell Verify (B={})!", batch);
            }
            self.graph_verify_b = batch;
        }
    }

    /// Execute 40-layer Batched-Doorbell Verification for `tokens` (`B = 2..=4`) in ONE CUDA Graph launch!
    /// Returns `[pred_0, pred_1, ..., pred_{B-1}]` and leaves `h_trunk[0..B]` in `self.d_res_hc`.
    pub fn forward_verify_batch_doorbell(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        temperature: f32,
        top_k: i32,
        min_p: f32,
    ) -> [i32; 8] {
        let batch = tokens.len();
        assert!((2..=8).contains(&batch));

        self.sync_slot_table_if_dirty();
        if self.graph_verify.is_null() || self.graph_verify_b != batch {
            self.capture_verify_graph(batch);
        }

        // Write tentative tokens to history for Engram n-gram lookup (truncated to accepted count on commit!)
        if self.token_history.len() < start_pos + batch {
            self.token_history.resize(start_pos + batch, -1);
        }
        for bi in 0..batch {
            self.token_history[start_pos + bi] = tokens[bi];
        }

        self.batch_doorbell_seq = self.batch_doorbell_seq.wrapping_add(1).max(1);
        let seq = self.batch_doorbell_seq;
        let temp_bits = temperature.to_bits();
        let samp_ctrl = pack_sampler_ctrl(min_p, top_k);

        // 1. Dequantize B token embeddings (~1.2 us) & LAUNCH 40-Layer Verify CUDA Graph IMMEDIATELY!
        unsafe {
            let vin = &mut *self.h_verify_step;
            for bi in 0..batch {
                let mut x = self.rng_state;
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                self.rng_state = x;
                vin.ctrl[bi] = [seq, temp_bits, (x ^ (x >> 32)) as u32, samp_ctrl];
                vin.positions[bi] = (start_pos + bi) as i32;
                let tid = (tokens[bi].max(0) as usize).min(self.cfg.n_vocab - 1);
                let row_ptr = self.token_embd_ram.ptr.add(tid * self.token_embd_row_bytes);
                fg_cpu_dequant_q4k_row(row_ptr, vin.tok_emb.as_mut_ptr().add(bi * self.cfg.n_embd), self.cfg.n_embd as i32);
            }
        }

        if let Some(cache) = &mut self.expert_cache {
            cache.on_token_step();
        }

        let t_db = Instant::now();
        unsafe {
            fg_cuda_graph_launch(self.graph_verify, self.stream);
        }

        // 2. Overlap B Engram lookups with GPU Layer 0!
        let t_eng = Instant::now();
        unsafe {
            let vin = &mut *self.h_verify_step;
            if let Some(eng) = &mut self.engram {
                for bi in 0..batch {
                    let p = (start_pos + bi) as isize;
                    let prev1 = if p >= 1 { self.token_history[(p - 1) as usize] } else { -1 };
                    let prev2 = if p >= 2 { self.token_history[(p - 2) as usize] } else { -1 };
                    let dst = &mut vin.ple_emb[bi * self.cfg.n_embd..(bi + 1) * self.cfg.n_embd];
                    eng.lookup_token(tokens[bi], prev1, prev2, dst);
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            std::ptr::write_volatile(&mut vin.ple_ready, seq);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        }
        self.prof_engram_us += t_eng.elapsed().as_secs_f64() * 1e6;

        // 3. Co-execute grouped cold experts across all 40 layers in true hardware parallel with RTX 4060!
        let mut step_cold = 0u64;
        let mut best_promo: Option<(usize, usize, f32)> = None;
        for l in 0..self.cfg.n_layer {
            let layer = &self.layers[l];
            let mut n_hot = 0i32;
            let mut n_cold = 0i32;
            let mut all_eids = [-1i32; 64];
            let mut wait_us = 0.0f64;
            let mut work_us = 0.0f64;
            unsafe {
                let h_db_layer = self.h_batch_doorbell.add(l * self.batch_doorbell_stride) as *mut c_void;
                fg_cpu_doorbell_run_layer_batch(
                    h_db_layer, seq,
                    layer.gate_up_exps.ptr, layer.gate_up_exp_bytes,
                    layer.down_exps.ptr, layer.down_exp_bytes, layer.down_qtype,
                    self.cfg.n_embd as i32, self.cfg.n_ff_exp as i32,
                    &mut n_hot, &mut n_cold, all_eids.as_mut_ptr(),
                    &mut wait_us, &mut work_us,
                );
            }
            self.prof_cpu_wait_us += wait_us;
            self.prof_cpu_work_us += work_us;
            step_cold += n_cold as u64;
            if let Some(cache) = &mut self.expert_cache {
                if cache.poll_pending_promo() {
                    self.slot_table_dirty = true;
                }
                if let Some(miss_eid) = cache.record_doorbell_routing(l, &all_eids[..batch * 8]) {
                    if cache.has_free_slots_for_layer(l) {
                        let _ = cache.try_promote_async(l, miss_eid, layer.gate_up_exps.ptr, layer.down_exps.ptr);
                    } else {
                        let sc = cache.meta[l][miss_eid].score;
                        if best_promo.map_or(true, |(_, _, bsc)| sc > bsc) {
                            best_promo = Some((l, miss_eid, sc));
                        }
                    }
                }
                // Fire 1 mid-model async PCIe promo at layer 19 (overlaps layers 20..39!) so B=2 adapts as fast as B=1!
                if l == 19 {
                    if let Some((pl, pe, _)) = best_promo.take() {
                        let pl_layer = &self.layers[pl];
                        let _ = cache.try_promote_async(pl, pe, pl_layer.gate_up_exps.ptr, pl_layer.down_exps.ptr);
                    }
                }
            }
        }
        self.prof_doorbell_us += t_db.elapsed().as_secs_f64() * 1e6;

        // 4. Overlap 1 async PCIe promotion with GPU Batched Q6_K LM Head!
        let t_tail = Instant::now();
        if let (Some(cache), Some((pl, pe, _))) = (&mut self.expert_cache, best_promo) {
            if cache.poll_pending_promo() {
                self.slot_table_dirty = true;
            }
            let layer = &self.layers[pl];
            let _ = cache.try_promote_async(pl, pe, layer.gate_up_exps.ptr, layer.down_exps.ptr);
        }

        self.prof_decode_steps += 1;
        self.prof_cold_experts += step_cold;

        let preds = unsafe {
            fg_cuda_stream_sync(self.stream);
            (*self.h_verify_step).out_toks
        };
        if let Some(cache) = &mut self.expert_cache {
            if cache.poll_pending_promo() {
                self.slot_table_dirty = true;
            }
        }
        self.prof_tail_sync_us += t_tail.elapsed().as_secs_f64() * 1e6;
        preds
    }

    /// Zero-copy exact commit of `n_accepted` (`1..=8`) tokens to PLE + 30 GDN recurrent states via Captured CUDA Graph (0.02 ms CPU)!
    pub fn commit_verify_states(&mut self, start_pos: usize, n_accepted: usize) {
        assert!((1..=8).contains(&n_accepted));
        let idx = n_accepted - 1;
        let st = self.stream;

        if self.graph_commit[idx].is_null() {
            let n_acc = n_accepted as i32;
            let hc_dim = (self.cfg.hc_count * self.cfg.n_embd) as i32;
            unsafe {
                fg_cuda_stream_sync(st);
                fg_cuda_graph_begin_capture(st);
                for layer in &self.layers {
                    if let Some(ple) = &layer.ple {
                        fq_cuda_ple_commit_replay(
                            ple.saved_ple_nc.as_f32(),
                            ple.ple_conv_hist.as_f32(),
                            hc_dim,
                            n_acc,
                            st,
                        );
                    }
                    if let AttnBranch::Gdn(gdn) = &layer.attn {
                        fq_cuda_gdn_commit_replay(
                            gdn.saved_qkvz.as_f32(),
                            gdn.saved_k.as_f32(),
                            gdn.saved_v.as_f32(),
                            gdn.saved_g.as_f32(),
                            gdn.saved_beta.as_f32(),
                            gdn.conv_hist.as_f32(),
                            gdn.ssm_state.as_f32(),
                            n_acc,
                            st,
                        );
                    }
                }
                self.graph_commit[idx] = fg_cuda_graph_end_capture(st);
                if self.graph_commit[idx].is_null() {
                    panic!("CUDA Graph capture failed for commit_verify_states (n={})!", n_accepted);
                }
            }
        }

        unsafe {
            fg_cuda_graph_launch(self.graph_commit[idx], st);
        }
        self.token_history.truncate(start_pos + n_accepted);
    }

    /// Temporarily free the ~3.8 GB hot-expert VRAM cache so an external GPU translator
    /// (Gemma-4-E4B) can run at ~100 tok/s in VRAM without touching Qwen 4's KV/SSM context.
    pub fn suspend_expert_cache_vram(&mut self) -> Result<()> {
        unsafe { fg_cuda_stream_sync(self.stream) };
        if !self.graph_doorbell.is_null() {
            unsafe { fg_cuda_graph_destroy(self.graph_doorbell) };
            self.graph_doorbell = std::ptr::null_mut();
        }
        if !self.graph_verify.is_null() {
            unsafe { fg_cuda_graph_destroy(self.graph_verify) };
            self.graph_verify = std::ptr::null_mut();
            self.graph_verify_b = 0;
        }
        if let Some(ref mut cache) = self.expert_cache {
            cache.suspend_vram()?;
        }
        Ok(())
    }

    /// Re-allocate the hot-expert VRAM cache and re-upload all previously warm experts from RAM (~0.35s).
    pub fn resume_expert_cache_vram(&mut self) -> Result<()> {
        let layers = &self.layers;
        if let Some(ref mut cache) = self.expert_cache {
            cache.resume_vram(|l| (layers[l].gate_up_exps.ptr, layers[l].down_exps.ptr))?;
        }
        self.slot_table_dirty = true;
        Ok(())
    }
}

pub fn sample_argmax(logits: &[f32]) -> i32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as i32
}
