use crate::engine::{gemv_preq, upload_raw, upload_weight, upload_weight_q80, GpuWeight, QsaLayerWeights, Qwen4Engine};
use crate::ffi::*;
use crate::gguf::GgufFile;
use anyhow::{Context, Result};
use std::ffi::c_void;
use std::fs::File;
use std::path::Path;
use std::time::Instant;

#[repr(C)]
pub struct MtpStepMapped {
    pub ctrl: [u32; 4],
    pub positions: [i32; 4],
    pub out_tok: i32,
    pub _pad: [i32; 7],
    pub tok_emb: [f32; 4 * 2048],
}

/// Native Qwen 4 Multi-Token Prediction (MTP) Speculative Draft Head (`blk.40`).
/// Shares `token_embd_ram` and `output_w` (`output.weight`) with `Qwen4Engine` -> ~67 MB VRAM total!
pub struct MtpHead {
    // NextN input projection
    pub enorm: CudaBuf,          // [2048] F32
    pub hnorm: CudaBuf,          // [8192] F32 (grouped [4, 2048])
    pub eh_proj: GpuWeight,      // [4096 -> 2048] Q4_K

    // blk.40 Hyper-Connections (Q8_0)
    pub hc_attn_norm: CudaBuf,
    pub hc_attn_down_inject: GpuWeight,
    pub hc_attn_up: GpuWeight,
    pub hc_ffn_norm: CudaBuf,
    pub hc_ffn_down_inject: GpuWeight,
    pub hc_ffn_up: GpuWeight,

    // blk.40 QSA Attention + 32K Q8_0 KV & Indexer Cache
    pub qsa: QsaLayerWeights,

    // blk.40 Router + Shared Expert (VRAM) + 256 MoE Experts (RAM)
    pub router_w: GpuWeight,
    pub shexp_gate_inp: CudaBuf,
    pub shexp_gate: GpuWeight,
    pub shexp_up: GpuWeight,
    pub shexp_down: GpuWeight,
    pub gate_up_exps: AlignedRamBuf,
    pub gate_up_exp_bytes: usize,
    pub down_exps: AlignedRamBuf,
    pub down_exp_bytes: usize,
    pub down_qtype: i32,

    // NextN output head mixer (Q8_0)
    pub hc_head_norm: CudaBuf,
    pub hc_head_down: GpuWeight,
    pub hc_head_up: GpuWeight,

    // Scratch buffers for MTP
    pub d_concat: CudaBuf,       // [max_batch * 4, 4096] F32
    pub d_mtp_res_hc: CudaBuf,   // [max_batch, 8192] F32
    pub d_mtp_h_anchor: CudaBuf, // [4, 8192] F32 (holds pending refresh h_trunk[0..m] + anchor h_trunk[m]!)
    pub d_mtp_h_cur: CudaBuf,    // [1, 8192] F32 (rolling h during K recursive draft steps!)
    pub d_draft_tok_out: CudaBuf,// [1] i32
    pub h_draft_tok_out: PinnedBuf,
    // Deferred MTP KV refresh from accepted drafts -> fused into next cycle's draft step 0!
    pub pending_refresh_toks: Vec<i32>,
    pub pending_refresh_pos: usize,
    pub saved_h_anchor_ram: Option<Vec<u8>>,

    // 1-Layer Mapped Doorbell + Captured CUDA Graphs for MTP Draft (batch = 1..=4)!
    pub d_all_minus_one: CudaBuf, // [256] i32 = -1
    pub h_mtp_db: *mut u8,
    pub d_mtp_db: *mut u8,
    pub h_mtp_step: *mut MtpStepMapped,
    pub d_mtp_step: *mut MtpStepMapped,
    pub mtp_seq: u32,
    pub graph_mtp: [*mut c_void; 4],

    // Telemetry
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub verify_cycles: u64,
    pub prof_draft_us: f64,
    pub prof_verify_us: f64,
    pub prof_commit_us: f64,
}

impl MtpHead {
    pub fn try_load_adjacent(main_model_path: &str, max_ctx: usize, max_batch: usize) -> Result<Option<Self>> {
        let p = Path::new(main_model_path);
        let dir = p.parent().unwrap_or_else(|| Path::new("."));
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let cand = dir.join(format!("mtp-{}", fname));
        if !cand.exists() {
            return Ok(None);
        }
        Self::load(cand.to_str().unwrap(), max_ctx, max_batch).map(Some)
    }

    pub fn load(mtp_path: &str, max_ctx: usize, max_batch: usize) -> Result<Self> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(mtp_path)?;
        let mut file = File::open(mtp_path)?;

        let n_embd = gguf.get_u32("qwen4exp.embedding_length").unwrap_or(2048) as usize;
        let hc_count = gguf.get_u32("qwen4exp.hyper_connection.count").unwrap_or(4) as usize;
        let n_head_kv = gguf.get_u32("qwen4exp.attention.head_count_kv").unwrap_or(2) as usize;
        let head_dim = gguf.get_u32("qwen4exp.attention.key_length").unwrap_or(256) as usize;
        let n_expert = gguf.get_u32("qwen4exp.expert_count").unwrap_or(256) as usize;
        let n_ff_exp = gguf.get_u32("qwen4exp.expert_feed_forward_length").unwrap_or(512) as usize;

        // MTP layer index is block_count - 1 (40)
        let il = gguf.get_u32("qwen4exp.block_count").unwrap_or(41) as usize - 1;
        let p = |s: &str| format!("blk.{}.{}", il, s);

        let enorm = upload_raw(&gguf, &mut file, &p("nextn.enorm.weight"))?;
        let hnorm = upload_raw(&gguf, &mut file, &p("nextn.hnorm.weight"))?;
        let eh_proj = upload_weight(&gguf, &mut file, &p("nextn.eh_proj.weight"))?;

        let hc_attn_norm = upload_raw(&gguf, &mut file, &p("hc_attn_norm.weight"))?;
        let hc_attn_down_inject = upload_weight_q80(&gguf, &mut file, &p("hc_attn_down_inject.weight"))?;
        let hc_attn_up = upload_weight_q80(&gguf, &mut file, &p("hc_attn_up.weight"))?;
        let hc_ffn_norm = upload_raw(&gguf, &mut file, &p("hc_ffn_norm.weight"))?;
        let hc_ffn_down_inject = upload_weight_q80(&gguf, &mut file, &p("hc_ffn_down_inject.weight"))?;
        let hc_ffn_up = upload_weight_q80(&gguf, &mut file, &p("hc_ffn_up.weight"))?;

        let kv_elems = max_ctx * n_head_kv * head_dim;
        let kv_scale_bytes = max_ctx * n_head_kv * (head_dim / 32) * 2;
        let kv_buf_bytes = kv_elems + kv_scale_bytes;
        let idx_raw_bytes = 64 * 128 * 2;
        let idx_pool_bytes = ((max_ctx + 3) / 4) * 128 * 2;

        let qsa = QsaLayerWeights {
            attn_q: upload_weight(&gguf, &mut file, &p("attn_q.weight"))?,
            attn_k: upload_weight(&gguf, &mut file, &p("attn_k.weight"))?,
            attn_v: upload_weight(&gguf, &mut file, &p("attn_v.weight"))?,
            attn_output: upload_weight(&gguf, &mut file, &p("attn_output.weight"))?,
            attn_q_norm: upload_raw(&gguf, &mut file, &p("attn_q_norm.weight"))?,
            attn_k_norm: upload_raw(&gguf, &mut file, &p("attn_k_norm.weight"))?,
            idx_q_proj: upload_weight(&gguf, &mut file, &p("indexer.q_proj.weight"))?,
            idx_k_proj: upload_weight(&gguf, &mut file, &p("indexer.k_proj.weight"))?,
            idx_q_norm: upload_raw(&gguf, &mut file, &p("indexer.q_norm.weight"))?,
            idx_k_norm: upload_raw(&gguf, &mut file, &p("indexer.k_norm.weight"))?,
            k_cache: CudaBuf::alloc_zero(kv_buf_bytes)?,
            v_cache: CudaBuf::alloc_zero(kv_buf_bytes)?,
            idx_k_raw_cache: CudaBuf::alloc_zero(idx_raw_bytes)?,
            idx_k_pool_cache: CudaBuf::alloc_zero(idx_pool_bytes)?,
        };

        let router_w = upload_weight_q80(&gguf, &mut file, &p("ffn_gate_inp.weight"))?;
        let shexp_gate_inp = upload_raw(&gguf, &mut file, &p("ffn_gate_inp_shexp.weight"))?;
        let shexp_gate = upload_weight(&gguf, &mut file, &p("ffn_gate_shexp.weight"))?;
        let shexp_up = upload_weight(&gguf, &mut file, &p("ffn_up_shexp.weight"))?;
        let shexp_down = upload_weight(&gguf, &mut file, &p("ffn_down_shexp.weight"))?;

        let g_info = gguf.tensors.get(&p("ffn_gate_exps.weight")).context("Missing MTP ffn_gate_exps")?;
        let u_info = gguf.tensors.get(&p("ffn_up_exps.weight")).context("Missing MTP ffn_up_exps")?;
        let g_raw = gguf.read_tensor_bytes(&mut file, &p("ffn_gate_exps.weight"))?;
        let u_raw = gguf.read_tensor_bytes(&mut file, &p("ffn_up_exps.weight"))?;
        let row_bytes = (n_embd / 256) * 144;
        let gate_up_total = g_info.nbytes + u_info.nbytes;
        let gate_up_exp_bytes = gate_up_total / n_expert;
        let gate_up_exps = AlignedRamBuf::alloc(gate_up_total)?;
        unsafe {
            fg_cpu_pack_interleaved_gate_up(
                g_raw.as_ptr(), u_raw.as_ptr(), gate_up_exps.ptr,
                n_expert as i32, n_ff_exp as i32, row_bytes,
            );
        }

        let dn_info = gguf.tensors.get(&p("ffn_down_exps.weight")).context("Missing MTP ffn_down_exps")?;
        let down_qtype = dn_info.qtype as i32;
        let down_exp_bytes = dn_info.nbytes / n_expert;
        let mut down_exps = AlignedRamBuf::alloc(dn_info.nbytes)?;
        gguf.read_tensor_into(&mut file, &p("ffn_down_exps.weight"), down_exps.as_mut_slice())?;

        let hc_head_norm = upload_raw(&gguf, &mut file, &p("nextn.hc_head_norm.weight"))?;
        let hc_head_down = upload_weight_q80(&gguf, &mut file, &p("nextn.hc_head_down.weight"))?;
        let hc_head_up = upload_weight_q80(&gguf, &mut file, &p("nextn.hc_head_up.weight"))?;

        let hc_dim = hc_count * n_embd;
        let d_concat = CudaBuf::alloc(max_batch * hc_count * (2 * n_embd) * 4)?;
        let d_mtp_res_hc = CudaBuf::alloc(max_batch * hc_dim * 4)?;
        let d_mtp_h_anchor = CudaBuf::alloc_zero(4 * hc_dim * 4)?;
        let d_mtp_h_cur = CudaBuf::alloc_zero(hc_dim * 4)?;
        let d_draft_tok_out = CudaBuf::alloc(4)?;
        let h_draft_tok_out = PinnedBuf::alloc(4)?;

        let d_all_minus_one = CudaBuf::alloc(256 * 4)?;
        let minus_ones = [-1i32; 256];
        d_all_minus_one.copy_from_host(unsafe {
            std::slice::from_raw_parts(minus_ones.as_ptr() as *const u8, 256 * 4)
        })?;

        let db_stride = unsafe { fg_batch_doorbell_layer_stride() };
        let mut d_db_void: *mut c_void = std::ptr::null_mut();
        let h_mtp_db = unsafe { fg_cuda_malloc_mapped(db_stride, &mut d_db_void) } as *mut u8;
        let d_mtp_db = d_db_void as *mut u8;

        let mut d_step_void: *mut c_void = std::ptr::null_mut();
        let h_mtp_step = unsafe { fg_cuda_malloc_mapped(std::mem::size_of::<MtpStepMapped>(), &mut d_step_void) } as *mut MtpStepMapped;
        let d_mtp_step = d_step_void as *mut MtpStepMapped;

        println!(
            "Native MTP Head loaded (blk.{}) in {:.2}s (~67 MB VRAM incl. {}K KV + 498 MB RAM experts)",
            il, t0.elapsed().as_secs_f64(), max_ctx / 1024
        );

        Ok(Self {
            enorm, hnorm, eh_proj,
            hc_attn_norm, hc_attn_down_inject, hc_attn_up,
            hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up,
            qsa, router_w, shexp_gate_inp, shexp_gate, shexp_up, shexp_down,
            gate_up_exps, gate_up_exp_bytes, down_exps, down_exp_bytes, down_qtype,
            hc_head_norm, hc_head_down, hc_head_up,
            d_concat, d_mtp_res_hc, d_mtp_h_anchor, d_mtp_h_cur,
            d_draft_tok_out, h_draft_tok_out,
            pending_refresh_toks: Vec::new(),
            pending_refresh_pos: 0,
            saved_h_anchor_ram: None,
            d_all_minus_one,
            h_mtp_db, d_mtp_db,
            h_mtp_step, d_mtp_step,
            mtp_seq: 0,
            graph_mtp: [std::ptr::null_mut(); 4],
            total_drafted: 0, total_accepted: 0, verify_cycles: 0,
            prof_draft_us: 0.0, prof_verify_us: 0.0, prof_commit_us: 0.0,
        })
    }

    /// Run MTP layer (`blk.40`) on `batch` pairs `(tokens[b], h_in_ptr[b])` at `start_pos..start_pos+batch`.
    /// Leaves updated `h_nextn` in `self.d_mtp_res_hc`!
    /// If `sample_greedy_b1` is true (only for `batch == 1`), runs `nextn.hc_head` + `output_w` + GPU argmax and returns draft token ID!
    pub fn forward_mtp(
        &mut self,
        eng: &mut Qwen4Engine,
        tokens: &[i32],
        h_in_gpu: *const f32,
        start_pos: usize,
        sample_greedy_b1: bool,
    ) -> i32 {
        let batch = tokens.len();
        let n_embd = eng.cfg.n_embd;
        let hc = eng.cfg.hc_count;
        let hc_lr = eng.cfg.hc_low_rank;
        let eps = eng.cfg.rms_eps;
        let st = eng.stream;

        // Dequantize token embeddings on CPU + upload positions & tok_emb
        {
            let pos_s = eng.h_positions.as_i32_mut(batch);
            for b in 0..batch {
                pos_s[b] = (start_pos + b) as i32;
            }
        }
        for b in 0..batch {
            let tid = (tokens[b].max(0) as usize).min(eng.cfg.n_vocab - 1);
            unsafe {
                let row_ptr = eng.token_embd_ram.ptr.add(tid * eng.token_embd_row_bytes);
                let dst = (eng.h_tok_emb.ptr as *mut f32).add(b * n_embd);
                fg_cpu_dequant_q4k_row(row_ptr, dst, n_embd as i32);
            }
        }

        unsafe {
            fg_cuda_memcpy_h2d_async(eng.d_positions.ptr, eng.h_positions.ptr as *const c_void, batch * 4, st);
            fg_cuda_memcpy_h2d_async(eng.d_tok_emb.ptr, eng.h_tok_emb.ptr as *const c_void, batch * n_embd * 4, st);

            // 1. [enorm(e) ; hnorm(h)_s] -> eh_proj -> d_mtp_res_hc [batch, 4, 2048]
            fq_cuda_mtp_enorm_hnorm_concat(
                eng.d_tok_emb.as_f32(), h_in_gpu,
                self.enorm.as_f32(), self.hnorm.as_f32(),
                self.d_concat.as_f32(),
                n_embd as i32, hc as i32, batch as i32, eps, st,
            );
            fg_cuda_gemv(
                self.eh_proj.qtype, self.eh_proj.buf.ptr,
                self.d_concat.as_f32(), self.d_mtp_res_hc.as_f32(),
                self.eh_proj.out_dim, self.eh_proj.in_dim, (batch * hc) as i32, st,
            );

            // 2. Attn HC Mix (Fused Q8_0!)
            if batch == 1 {
                fq_cuda_hc_mix_fused_q80_b1(
                    self.d_mtp_res_hc.as_f32(), self.hc_attn_norm.as_f32(),
                    self.hc_attn_down_inject.buf.ptr, self.hc_attn_down_inject.out_dim,
                    self.hc_attn_up.buf.ptr,
                    eng.d_hc_xn.as_f32(), eng.d_hc_lo.as_f32(), eng.d_hc_inject.as_f32(), eng.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, eps, st,
                );
            } else if batch <= 4 {
                fq_cuda_hc_mix_fused_q80_batch(
                    self.d_mtp_res_hc.as_f32(), self.hc_attn_norm.as_f32(),
                    self.hc_attn_down_inject.buf.ptr, self.hc_attn_down_inject.out_dim,
                    self.hc_attn_up.buf.ptr,
                    eng.d_hc_xn.as_f32(), eng.d_hc_lo.as_f32(), eng.d_hc_inject.as_f32(), eng.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, batch as i32, eps, st,
                );
            } else {
                fq_cuda_hc_group_rmsnorm(self.d_mtp_res_hc.as_f32(), self.hc_attn_norm.as_f32(), eng.d_hc_xn.as_f32(), n_embd as i32, hc as i32, batch as i32, eps, st);
                fg_cuda_gemv(self.hc_attn_down_inject.qtype, self.hc_attn_down_inject.buf.ptr, eng.d_hc_xn.as_f32(), eng.d_hc_lo_inj.as_f32(), self.hc_attn_down_inject.out_dim, self.hc_attn_down_inject.in_dim, batch as i32, st);
                fq_cuda_hc_down_silu_split(eng.d_hc_lo_inj.as_f32(), eng.d_hc_lo.as_f32(), eng.d_hc_inject.as_f32(), hc_lr as i32, hc as i32, batch as i32, st);
                fg_cuda_gemv(self.hc_attn_up.qtype, self.hc_attn_up.buf.ptr, eng.d_hc_lo.as_f32(), eng.d_hc_gate.as_f32(), self.hc_attn_up.out_dim, self.hc_attn_up.in_dim, batch as i32, st);
                fq_cuda_hc_pre_gated(eng.d_hc_xn.as_f32(), eng.d_hc_gate.as_f32(), eng.d_cur.as_f32(), n_embd as i32, hc as i32, batch as i32, st);
            }

            // 3. QSA Attention (blk.40)
            let qsa = &self.qsa;
            fg_cuda_gemv(qsa.attn_q.qtype, qsa.attn_q.buf.ptr, eng.d_cur.as_f32(), eng.d_qsa_qfull.as_f32(), qsa.attn_q.out_dim, qsa.attn_q.in_dim, batch as i32, st);
            fg_cuda_gemv(qsa.attn_k.qtype, qsa.attn_k.buf.ptr, eng.d_cur.as_f32(), eng.d_qsa_k.as_f32(), qsa.attn_k.out_dim, qsa.attn_k.in_dim, batch as i32, st);
            fg_cuda_gemv(qsa.attn_v.qtype, qsa.attn_v.buf.ptr, eng.d_cur.as_f32(), eng.d_qsa_v.as_f32(), qsa.attn_v.out_dim, qsa.attn_v.in_dim, batch as i32, st);
            fg_cuda_gemv(qsa.idx_q_proj.qtype, qsa.idx_q_proj.buf.ptr, eng.d_cur.as_f32(), eng.d_idx_q.as_f32(), qsa.idx_q_proj.out_dim, qsa.idx_q_proj.in_dim, batch as i32, st);
            fg_cuda_gemv(qsa.idx_k_proj.qtype, qsa.idx_k_proj.buf.ptr, eng.d_cur.as_f32(), eng.d_idx_k.as_f32(), qsa.idx_k_proj.out_dim, qsa.idx_k_proj.in_dim, batch as i32, st);

            fq_cuda_qsa_q_norm_rope_split(
                eng.d_qsa_qfull.as_f32(), qsa.attn_q_norm.as_f32(), eng.d_positions.as_i32(),
                eng.d_qsa_q.as_f32(), eng.d_qsa_gate.as_f32(),
                eng.cfg.n_head as i32, eng.cfg.head_dim as i32, eng.cfg.rope_dims as i32,
                batch as i32, eps, eng.cfg.rope_freq_base, st,
            );
            fq_cuda_qsa_kv_store_q8(
                eng.d_qsa_k.as_f32(), eng.d_qsa_v.as_f32(), qsa.attn_k_norm.as_f32(), eng.d_positions.as_i32(),
                qsa.k_cache.ptr, qsa.v_cache.ptr,
                eng.cfg.n_head_kv as i32, eng.cfg.head_dim as i32, eng.cfg.rope_dims as i32,
                eng.cfg.max_ctx as i32, batch as i32, eps, eng.cfg.rope_freq_base, st,
            );
            fq_cuda_qsa_indexer_and_attn(
                eng.d_qsa_q.as_f32(), eng.d_qsa_gate.as_f32(),
                qsa.k_cache.ptr, qsa.v_cache.ptr,
                eng.d_idx_q.as_f32(), eng.d_idx_k.as_f32(),
                qsa.idx_q_norm.as_f32(), qsa.idx_k_norm.as_f32(),
                qsa.idx_k_raw_cache.ptr, qsa.idx_k_pool_cache.ptr,
                eng.d_positions.as_i32(), eng.d_attn_out.as_f32(),
                eng.cfg.n_head as i32, eng.cfg.n_head_kv as i32, eng.cfg.head_dim as i32, eng.cfg.rope_dims as i32,
                eng.cfg.max_ctx as i32, (eng.cfg.indexer_top_k / eng.cfg.compress_ratio) as i32,
                batch as i32, eps, eng.cfg.rope_freq_base, st,
            );
            fg_cuda_gemv(qsa.attn_output.qtype, qsa.attn_output.buf.ptr, eng.d_attn_out.as_f32(), eng.d_proj.as_f32(), qsa.attn_output.out_dim, qsa.attn_output.in_dim, batch as i32, st);

            // 4. Attn HC Combine + FFN HC Mix
            fq_cuda_hc_combine(self.d_mtp_res_hc.as_f32(), eng.d_proj.as_f32(), eng.d_hc_inject.as_f32(), n_embd as i32, hc as i32, batch as i32, st);

            if batch == 1 {
                fq_cuda_hc_mix_fused_q80_b1(
                    self.d_mtp_res_hc.as_f32(), self.hc_ffn_norm.as_f32(),
                    self.hc_ffn_down_inject.buf.ptr, self.hc_ffn_down_inject.out_dim,
                    self.hc_ffn_up.buf.ptr,
                    eng.d_hc_xn.as_f32(), eng.d_hc_lo.as_f32(), eng.d_hc_inject.as_f32(), eng.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, eps, st,
                );
            } else if batch <= 4 {
                fq_cuda_hc_mix_fused_q80_batch(
                    self.d_mtp_res_hc.as_f32(), self.hc_ffn_norm.as_f32(),
                    self.hc_ffn_down_inject.buf.ptr, self.hc_ffn_down_inject.out_dim,
                    self.hc_ffn_up.buf.ptr,
                    eng.d_hc_xn.as_f32(), eng.d_hc_lo.as_f32(), eng.d_hc_inject.as_f32(), eng.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, batch as i32, eps, st,
                );
            } else {
                fq_cuda_hc_group_rmsnorm(self.d_mtp_res_hc.as_f32(), self.hc_ffn_norm.as_f32(), eng.d_hc_xn.as_f32(), n_embd as i32, hc as i32, batch as i32, eps, st);
                fg_cuda_gemv(self.hc_ffn_down_inject.qtype, self.hc_ffn_down_inject.buf.ptr, eng.d_hc_xn.as_f32(), eng.d_hc_lo_inj.as_f32(), self.hc_ffn_down_inject.out_dim, self.hc_ffn_down_inject.in_dim, batch as i32, st);
                fq_cuda_hc_down_silu_split(eng.d_hc_lo_inj.as_f32(), eng.d_hc_lo.as_f32(), eng.d_hc_inject.as_f32(), hc_lr as i32, hc as i32, batch as i32, st);
                fg_cuda_gemv(self.hc_ffn_up.qtype, self.hc_ffn_up.buf.ptr, eng.d_hc_lo.as_f32(), eng.d_hc_gate.as_f32(), self.hc_ffn_up.out_dim, self.hc_ffn_up.in_dim, batch as i32, st);
                fq_cuda_hc_pre_gated(eng.d_hc_xn.as_f32(), eng.d_hc_gate.as_f32(), eng.d_cur.as_f32(), n_embd as i32, hc as i32, batch as i32, st);
            }

            // 5. Router + Shared Expert (GPU) + MoE (6C Zen 3 AVX2 = 0.35 ms!)
            fg_cuda_gemv(self.router_w.qtype, self.router_w.buf.ptr, eng.d_cur.as_f32(), eng.d_router_logits.as_f32(), self.router_w.out_dim, self.router_w.in_dim, batch as i32, st);
            fq_cuda_router_top8_256(eng.d_router_logits.as_f32(), eng.d_exp_ids.as_i32(), eng.d_exp_weights.as_f32(), batch as i32, st);
            fg_cuda_memcpy_d2h_async(eng.h_exp_ids.ptr as *mut c_void, eng.d_exp_ids.ptr, batch * 8 * 4, st);
            fg_cuda_memcpy_d2h_async(eng.h_exp_weights.ptr as *mut c_void, eng.d_exp_weights.ptr, batch * 8 * 4, st);
            fg_cuda_memcpy_d2h_async(eng.h_moe_in.ptr as *mut c_void, eng.d_cur.ptr, batch * n_embd * 4, st);

            fq_cuda_shexp_gate_scalar(self.shexp_gate_inp.as_f32(), eng.d_cur.as_f32(), eng.d_shexp_g.as_f32(), n_embd as i32, batch as i32, st);
            fq_cuda_shexp_gate_up_silu_q4k(self.shexp_gate.buf.ptr, self.shexp_up.buf.ptr, eng.d_cur.as_f32(), eng.d_shexp_mid.as_f32(), eng.cfg.n_ff_shexp as i32, n_embd as i32, batch as i32, st);
            fg_cuda_gemv(self.shexp_down.qtype, self.shexp_down.buf.ptr, eng.d_shexp_mid.as_f32(), eng.d_shexp_out.as_f32(), self.shexp_down.out_dim, self.shexp_down.in_dim, batch as i32, st);
            fg_cuda_stream_sync(st);

            fg_cpu_moe_forward(
                self.gate_up_exps.ptr, self.gate_up_exp_bytes,
                self.down_exps.ptr, self.down_exp_bytes, self.down_qtype,
                eng.h_moe_in.ptr as *const f32,
                eng.h_exp_ids.ptr as *const i32,
                eng.h_exp_weights.ptr as *const f32,
                eng.h_moe_cold.ptr as *mut f32,
                batch as i32, n_embd as i32, eng.cfg.n_ff_exp as i32,
            );
            fg_cuda_memcpy_h2d_async(eng.d_moe_cold.ptr, eng.h_moe_cold.ptr as *const c_void, batch * n_embd * 4, st);
            fq_cuda_merge_moe_hc_combine(
                self.d_mtp_res_hc.as_f32(),
                eng.d_shexp_out.as_f32(), eng.d_shexp_g.as_f32(),
                eng.d_moe_hot.as_f32(), eng.d_moe_cold.as_f32(),
                eng.d_hc_inject.as_f32(),
                n_embd as i32, hc as i32, batch as i32, 0, 1, st,
            );

            if sample_greedy_b1 {
                let last_res = self.d_mtp_res_hc.as_f32().add((batch - 1) * hc * n_embd);
                fq_cuda_hc_mix_fused_q80_b1(
                    last_res, self.hc_head_norm.as_f32(),
                    self.hc_head_down.buf.ptr, self.hc_head_down.out_dim,
                    self.hc_head_up.buf.ptr,
                    eng.d_hc_xn.as_f32(), eng.d_hc_lo.as_f32(), std::ptr::null_mut(), eng.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, eps, st,
                );
                fg_cuda_gemv(
                    eng.output_w.qtype, eng.output_w.buf.ptr,
                    eng.d_cur.as_f32(), eng.d_logits.as_f32(),
                    eng.output_w.out_dim, eng.output_w.in_dim, 1, st,
                );
                fg_cuda_argmax_batch(eng.d_logits.as_f32(), self.d_draft_tok_out.as_i32(), eng.cfg.n_vocab as i32, 1, st);
                fg_cuda_memcpy_d2h_async(self.h_draft_tok_out.ptr as *mut c_void, self.d_draft_tok_out.ptr, 4, st);
                fg_cuda_stream_sync(st);
                self.h_draft_tok_out.as_i32_slice(1)[0]
            } else {
                fg_cuda_stream_sync(st);
                0
            }
        }
    }

    /// Prefill prompt through BOTH main 40-layer model AND MTP `blk.40` (keeping exact shifted `(tok[p+1], h_trunk[p])` alignment!).
    /// Supports resuming from `start_pos > 0` when `eng` restored a recurrent snapshot (with `self.d_mtp_h_anchor` holding `h_trunk[start_pos - 1]`)!
    /// Returns first generated token `t_0` and saves `h_trunk[L-1]` in `self.d_mtp_h_anchor`.
    pub fn prefill_with_mtp_from(&mut self, eng: &mut Qwen4Engine, prompt_ids: &[i32], start_pos: usize) -> Result<i32> {
        let len = prompt_ids.len();
        let hc_bytes = eng.cfg.hc_count * eng.cfg.n_embd * 4;
        let prev_chunk_last_h = CudaBuf::alloc_zero(hc_bytes)?;
        let max_b = eng.max_batch;
        let h_mtp_batch = CudaBuf::alloc_zero(max_b * hc_bytes)?;

        if start_pos > 0 {
            unsafe {
                fg_cuda_memcpy_d2d(prev_chunk_last_h.ptr, self.d_mtp_h_anchor.ptr, hc_bytes);
            }
        }

        let mut pos = start_pos;
        let mut next_tok = 0i32;

        while pos < len {
            let chunk_end = (pos + max_b).min(len);
            let chunk_len = chunk_end - pos;
            let is_last = chunk_end == len;

            let logits = eng.forward(&prompt_ids[pos..chunk_end], pos, is_last)?;
            if is_last {
                next_tok = crate::engine::sample_argmax(logits);
            }

            if pos == 0 {
                if chunk_len > 1 {
                    self.forward_mtp(eng, &prompt_ids[1..chunk_end], eng.d_res_hc.as_f32(), 0, false);
                }
            } else {
                unsafe {
                    fg_cuda_memcpy_d2d(h_mtp_batch.ptr, prev_chunk_last_h.ptr, hc_bytes);
                    if chunk_len > 1 {
                        fg_cuda_memcpy_d2d(
                            (h_mtp_batch.ptr as *mut u8).add(hc_bytes) as *mut c_void,
                            eng.d_res_hc.ptr,
                            (chunk_len - 1) * hc_bytes,
                        );
                    }
                }
                self.forward_mtp(eng, &prompt_ids[pos..chunk_end], h_mtp_batch.as_f32(), pos - 1, false);
            }

            unsafe {
                fg_cuda_memcpy_d2d(
                    prev_chunk_last_h.ptr,
                    (eng.d_res_hc.ptr as *const u8).add((chunk_len - 1) * hc_bytes) as *const c_void,
                    hc_bytes,
                );
            }
            pos = chunk_end;
        }

        self.pending_refresh_toks.clear();
        unsafe {
            fg_cuda_memcpy_d2d(self.d_mtp_h_anchor.ptr, prev_chunk_last_h.ptr, hc_bytes);
        }
        Ok(next_tok)
    }

    pub fn prefill_with_mtp(&mut self, eng: &mut Qwen4Engine, prompt_ids: &[i32]) -> Result<i32> {
        self.prefill_with_mtp_from(eng, prompt_ids, 0)
    }

    pub fn save_h_anchor_snapshot(&mut self, hc_bytes: usize) -> Result<()> {
        let mut buf = vec![0u8; hc_bytes];
        unsafe {
            fg_cuda_memcpy_d2h(buf.as_mut_ptr() as *mut c_void, self.d_mtp_h_anchor.ptr, hc_bytes);
        }
        self.saved_h_anchor_ram = Some(buf);
        Ok(())
    }

    pub fn restore_h_anchor_snapshot(&mut self) -> Result<bool> {
        if let Some(ref buf) = self.saved_h_anchor_ram {
            unsafe {
                fg_cuda_memcpy_h2d(self.d_mtp_h_anchor.ptr, buf.as_ptr() as *const c_void, buf.len());
            }
            self.pending_refresh_toks.clear();
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Execute ONE native MTP speculative cycle:
    /// 1. Fused MTP KV refresh (of previous accepted drafts) + Draft `draft_k` (1..=3) tokens!
    /// 2. Verify all `B = draft_k + 1` tokens in ONE Batched-Doorbell CUDA Graph pass of the 40-layer main model
    /// 3. Zero-copy commit exact `m + 1` accepted tokens to GDN/PLE recurrent states (100% lossless!)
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
        let hc_bytes = eng.cfg.hc_count * eng.cfg.n_embd * 4;

        // 1. Hybrid Speculative Drafting:
        //    First try O(1) CPU Prompt Lookup Decoding (n-gram match in token_history, up to 3 draft tokens).
        //    On miss, fall back to Native MTP (blk.40) graphed drafting.
        let t_d = Instant::now();
        let mut verify_tokens = [0i32; 4];
        verify_tokens[0] = anchor_tok;

        let max_pld = 3usize.min(eng.cfg.max_ctx.saturating_sub(anchor_pos + 2));
        let k_pld = crate::pld::lookup_draft_tokens(
            &eng.token_history,
            anchor_tok,
            max_pld,
            &mut verify_tokens[1..4],
        );

        let used_pld = k_pld > 0;
        let k = if used_pld { k_pld } else { draft_k.clamp(1, 3) };
        let b = k + 1;

        if !used_pld {
            let mtp_base_pos = anchor_pos.saturating_sub(1);
            let mut step0_toks = [0i32; 4];
            let step0_len;
            let step0_start_pos;
            if !self.pending_refresh_toks.is_empty() {
                let m_prev = self.pending_refresh_toks.len();
                for j in 0..m_prev {
                    step0_toks[j] = self.pending_refresh_toks[j];
                }
                step0_toks[m_prev] = anchor_tok;
                step0_len = m_prev + 1;
                step0_start_pos = self.pending_refresh_pos;
                self.pending_refresh_toks.clear();
            } else {
                step0_toks[0] = anchor_tok;
                step0_len = 1;
                step0_start_pos = mtp_base_pos;
            }

            // Draft step 0 (Graphed 1-Layer Doorbell MTP: reads blk.40 ONCE for both KV refresh + first draft!)
            let d0 = self.forward_mtp_draft_graphed(eng, &step0_toks[..step0_len], step0_start_pos);
            verify_tokens[1] = d0;
            if k > 1 {
                let mut cur_tok = d0;
                unsafe {
                    fg_cuda_memcpy_d2d_async(
                        self.d_mtp_h_anchor.ptr,
                        (self.d_mtp_res_hc.ptr as *const u8).add((step0_len - 1) * hc_bytes) as *const c_void,
                        hc_bytes,
                        eng.stream,
                    );
                }
                for i in 1..k {
                    let d_tok = self.forward_mtp_draft_graphed(eng, &[cur_tok], mtp_base_pos + i);
                    verify_tokens[i + 1] = d_tok;
                    cur_tok = d_tok;
                    if i + 1 < k {
                        unsafe {
                            fg_cuda_memcpy_d2d_async(self.d_mtp_h_anchor.ptr, self.d_mtp_res_hc.ptr, hc_bytes, eng.stream);
                        }
                    }
                }
            }
        }
        self.prof_draft_us += t_d.elapsed().as_secs_f64() * 1e6;

        // 2. Verify all `B = k + 1` tokens in ONE 40-layer Batched-Doorbell CUDA Graph pass!
        let t_v = Instant::now();
        let target_preds = eng.forward_verify_batch_doorbell(&verify_tokens[..b], anchor_pos, temperature, top_k, min_p);
        self.prof_verify_us += t_v.elapsed().as_secs_f64() * 1e6;

        // 3. Exact verification
        let mut m = 0usize;
        let mut accepted_drafts = Vec::with_capacity(k);
        while m < k && target_preds[m] == verify_tokens[m + 1] {
            accepted_drafts.push(verify_tokens[m + 1]);
            m += 1;
        }
        let next_anchor = target_preds[m];

        // 4. Zero-copy async copy h_trunk -> d_mtp_h_anchor + async GDN/PLE commit replay!
        let t_c = Instant::now();
        if used_pld {
            // Keep d_mtp_h_anchor[0] synced to h_trunk[anchor_pos + m] for the next MTP fallback step.
            unsafe {
                fg_cuda_memcpy_d2d_async(
                    self.d_mtp_h_anchor.ptr,
                    (eng.d_res_hc.ptr as *const u8).add(m * hc_bytes) as *const c_void,
                    hc_bytes,
                    eng.stream,
                );
            }
            eng.commit_verify_states(anchor_pos, m + 1);
            self.pending_refresh_toks.clear();
        } else {
            unsafe {
                fg_cuda_memcpy_d2d_async(self.d_mtp_h_anchor.ptr, eng.d_res_hc.ptr, (m + 1) * hc_bytes, eng.stream);
            }
            eng.commit_verify_states(anchor_pos, m + 1);
            if m >= 1 {
                self.pending_refresh_toks.clear();
                self.pending_refresh_toks.extend_from_slice(&verify_tokens[1..=m]);
                self.pending_refresh_pos = anchor_pos;
            }
        }
        self.prof_commit_us += t_c.elapsed().as_secs_f64() * 1e6;

        self.total_drafted += k as u64;
        self.total_accepted += m as u64;
        self.verify_cycles += 1;

        (accepted_drafts, next_anchor)
    }

    /// Capture 1-Layer Mapped Doorbell CUDA Graph for `MtpHead` (`batch = 1..=4`, reads `self.d_mtp_h_anchor`)!
    /// Eliminates 22 WDDM kernel launches + overlaps `blk.40` CPU MoE with GPU Shared Expert + runs LM head in-graph!
    fn capture_mtp_graph(&mut self, eng: &Qwen4Engine, batch: usize) {
        assert!((1..=4).contains(&batch));
        let idx = batch - 1;
        if !self.graph_mtp[idx].is_null() {
            unsafe { fg_cuda_graph_destroy(self.graph_mtp[idx]) };
            self.graph_mtp[idx] = std::ptr::null_mut();
        }
        let b = batch as i32;
        let n_embd = eng.cfg.n_embd;
        let hc = eng.cfg.hc_count;
        let hc_lr = eng.cfg.hc_low_rank;
        let eps = eng.cfg.rms_eps;
        let st = eng.stream;

        unsafe {
            fg_cuda_stream_sync(st);
            fg_cuda_graph_begin_capture(st);

            let d_seq_ptr = std::ptr::addr_of!((*self.d_mtp_step).ctrl) as *const c_void;
            let d_pos_ptr = std::ptr::addr_of!((*self.d_mtp_step).positions) as *const i32;
            let d_out_tok_ptr = std::ptr::addr_of_mut!((*self.d_mtp_step).out_tok) as *mut i32;
            let d_tok_emb_ptr = std::ptr::addr_of!((*self.d_mtp_step).tok_emb) as *const f32;

            // 1. [enorm(e) ; hnorm(h)_s] -> eh_proj -> d_mtp_res_hc [batch, 4, 2048]
            fq_cuda_mtp_enorm_hnorm_concat(
                d_tok_emb_ptr, self.d_mtp_h_anchor.as_f32(),
                self.enorm.as_f32(), self.hnorm.as_f32(),
                self.d_concat.as_f32(),
                n_embd as i32, hc as i32, b, eps, st,
            );
            fg_cuda_gemv(
                self.eh_proj.qtype, self.eh_proj.buf.ptr,
                self.d_concat.as_f32(), self.d_mtp_res_hc.as_f32(),
                self.eh_proj.out_dim, self.eh_proj.in_dim, (batch * hc) as i32, st,
            );

            // 2. Attn HC Mix (Fused Q8_0)
            if batch == 1 {
                fq_cuda_hc_mix_fused_q80_b1(
                    self.d_mtp_res_hc.as_f32(), self.hc_attn_norm.as_f32(),
                    self.hc_attn_down_inject.buf.ptr, self.hc_attn_down_inject.out_dim,
                    self.hc_attn_up.buf.ptr,
                    eng.d_hc_xn.as_f32(), eng.d_hc_lo.as_f32(), eng.d_hc_inject.as_f32(), eng.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, eps, st,
                );
            } else {
                fq_cuda_hc_mix_fused_q80_batch(
                    self.d_mtp_res_hc.as_f32(), self.hc_attn_norm.as_f32(),
                    self.hc_attn_down_inject.buf.ptr, self.hc_attn_down_inject.out_dim,
                    self.hc_attn_up.buf.ptr,
                    eng.d_hc_xn.as_f32(), eng.d_hc_lo.as_f32(), eng.d_hc_inject.as_f32(), eng.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, b, eps, st,
                );
            }

            // 3. QSA Attention (blk.40)
            let qsa = &self.qsa;
            fq_cuda_quantize_q81(eng.d_cur.as_f32(), eng.d_cur_q81.ptr, n_embd as i32, b, st);
            gemv_preq(&qsa.attn_q, eng.d_cur.as_f32(), eng.d_cur_q81.ptr, eng.d_qsa_qfull.as_f32(), b, st);
            gemv_preq(&qsa.attn_k, eng.d_cur.as_f32(), eng.d_cur_q81.ptr, eng.d_qsa_k.as_f32(), b, st);
            gemv_preq(&qsa.attn_v, eng.d_cur.as_f32(), eng.d_cur_q81.ptr, eng.d_qsa_v.as_f32(), b, st);
            gemv_preq(&qsa.idx_q_proj, eng.d_cur.as_f32(), eng.d_cur_q81.ptr, eng.d_idx_q.as_f32(), b, st);
            gemv_preq(&qsa.idx_k_proj, eng.d_cur.as_f32(), eng.d_cur_q81.ptr, eng.d_idx_k.as_f32(), b, st);

            fq_cuda_qsa_q_norm_rope_split(
                eng.d_qsa_qfull.as_f32(), qsa.attn_q_norm.as_f32(), d_pos_ptr,
                eng.d_qsa_q.as_f32(), eng.d_qsa_gate.as_f32(),
                eng.cfg.n_head as i32, eng.cfg.head_dim as i32, eng.cfg.rope_dims as i32,
                b, eps, eng.cfg.rope_freq_base, st,
            );
            fq_cuda_qsa_kv_store_q8(
                eng.d_qsa_k.as_f32(), eng.d_qsa_v.as_f32(), qsa.attn_k_norm.as_f32(), d_pos_ptr,
                qsa.k_cache.ptr, qsa.v_cache.ptr,
                eng.cfg.n_head_kv as i32, eng.cfg.head_dim as i32, eng.cfg.rope_dims as i32,
                eng.cfg.max_ctx as i32, b, eps, eng.cfg.rope_freq_base, st,
            );
            fq_cuda_qsa_indexer_and_attn(
                eng.d_qsa_q.as_f32(), eng.d_qsa_gate.as_f32(),
                qsa.k_cache.ptr, qsa.v_cache.ptr,
                eng.d_idx_q.as_f32(), eng.d_idx_k.as_f32(),
                qsa.idx_q_norm.as_f32(), qsa.idx_k_norm.as_f32(),
                qsa.idx_k_raw_cache.ptr, qsa.idx_k_pool_cache.ptr,
                d_pos_ptr, eng.d_attn_out.as_f32(),
                eng.cfg.n_head as i32, eng.cfg.n_head_kv as i32, eng.cfg.head_dim as i32, eng.cfg.rope_dims as i32,
                eng.cfg.max_ctx as i32, (eng.cfg.indexer_top_k / eng.cfg.compress_ratio) as i32,
                b, eps, eng.cfg.rope_freq_base, st,
            );
            fg_cuda_gemv(qsa.attn_output.qtype, qsa.attn_output.buf.ptr, eng.d_attn_out.as_f32(), eng.d_proj.as_f32(), qsa.attn_output.out_dim, qsa.attn_output.in_dim, b, st);

            // 4. Attn HC Combine + FFN HC Mix
            fq_cuda_hc_combine(self.d_mtp_res_hc.as_f32(), eng.d_proj.as_f32(), eng.d_hc_inject.as_f32(), n_embd as i32, hc as i32, b, st);
            if batch == 1 {
                fq_cuda_hc_mix_fused_q80_b1(
                    self.d_mtp_res_hc.as_f32(), self.hc_ffn_norm.as_f32(),
                    self.hc_ffn_down_inject.buf.ptr, self.hc_ffn_down_inject.out_dim,
                    self.hc_ffn_up.buf.ptr,
                    eng.d_hc_xn.as_f32(), eng.d_hc_lo.as_f32(), eng.d_hc_inject.as_f32(), eng.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, eps, st,
                );
            } else {
                fq_cuda_hc_mix_fused_q80_batch(
                    self.d_mtp_res_hc.as_f32(), self.hc_ffn_norm.as_f32(),
                    self.hc_ffn_down_inject.buf.ptr, self.hc_ffn_down_inject.out_dim,
                    self.hc_ffn_up.buf.ptr,
                    eng.d_hc_xn.as_f32(), eng.d_hc_lo.as_f32(), eng.d_hc_inject.as_f32(), eng.d_cur.as_f32(),
                    n_embd as i32, hc as i32, hc_lr as i32, b, eps, st,
                );
            }

            // 5. Router + Doorbell Dispatch (overlaps CPU blk.40 MoE with GPU Shared Expert!)
            fq_cuda_quantize_q81(eng.d_cur.as_f32(), eng.d_cur_q81.ptr, n_embd as i32, b, st);
            gemv_preq(&self.router_w, eng.d_cur.as_f32(), eng.d_cur_q81.ptr, eng.d_router_logits.as_f32(), b, st);
            fq_cuda_router_doorbell_batch_256(
                eng.d_router_logits.as_f32(), self.d_all_minus_one.as_i32(), eng.d_cur.as_f32(),
                eng.d_hot_slots.as_i32(), eng.d_exp_weights.as_f32(),
                self.d_mtp_db as *mut c_void, d_seq_ptr, n_embd as i32, b, st,
            );
            fq_cuda_shexp_gate_scalar(self.shexp_gate_inp.as_f32(), eng.d_cur.as_f32(), eng.d_shexp_g.as_f32(), n_embd as i32, b, st);
            fq_cuda_shexp_gate_up_silu_q4k_q81(self.shexp_gate.buf.ptr, self.shexp_up.buf.ptr, eng.d_cur_q81.ptr, eng.d_shexp_mid.as_f32(), eng.cfg.n_ff_shexp as i32, n_embd as i32, b, st);
            fg_cuda_gemv(self.shexp_down.qtype, self.shexp_down.buf.ptr, eng.d_shexp_mid.as_f32(), eng.d_shexp_out.as_f32(), self.shexp_down.out_dim, self.shexp_down.in_dim, b, st);

            fq_cuda_merge_moe_doorbell_batch_hc_combine(
                self.d_mtp_res_hc.as_f32(),
                eng.d_shexp_out.as_f32(), eng.d_shexp_g.as_f32(),
                eng.d_moe_hot.as_f32(), self.d_mtp_db as *mut c_void, eng.d_hc_inject.as_f32(),
                n_embd as i32, hc as i32, b, d_seq_ptr, st,
            );

            // 6. NextN HC Head + Shared LM Head + Argmax (on last batch element!)
            let last_res = self.d_mtp_res_hc.as_f32().add((batch - 1) * hc * n_embd);
            fq_cuda_hc_mix_fused_q80_b1(
                last_res, self.hc_head_norm.as_f32(),
                self.hc_head_down.buf.ptr, self.hc_head_down.out_dim,
                self.hc_head_up.buf.ptr,
                eng.d_hc_xn.as_f32(), eng.d_hc_lo.as_f32(), std::ptr::null_mut(), eng.d_cur.as_f32(),
                n_embd as i32, hc as i32, hc_lr as i32, eps, st,
            );
            fg_cuda_gemv(
                eng.output_w.qtype, eng.output_w.buf.ptr,
                eng.d_cur.as_f32(), eng.d_logits.as_f32(),
                eng.output_w.out_dim, eng.output_w.in_dim, 1, st,
            );
            fg_cuda_argmax_batch(eng.d_logits.as_f32(), d_out_tok_ptr, eng.cfg.n_vocab as i32, 1, st);

            self.graph_mtp[idx] = fg_cuda_graph_end_capture(st);
            if self.graph_mtp[idx].is_null() {
                panic!("CUDA Graph capture failed for MTP draft (batch={})!", batch);
            }
        }
    }

    fn forward_mtp_draft_graphed(&mut self, eng: &Qwen4Engine, tokens: &[i32], start_pos: usize) -> i32 {
        let batch = tokens.len();
        assert!((1..=4).contains(&batch));
        let idx = batch - 1;
        if self.graph_mtp[idx].is_null() {
            self.capture_mtp_graph(eng, batch);
        }

        self.mtp_seq = self.mtp_seq.wrapping_add(1).max(1);
        let seq = self.mtp_seq;
        let n_embd = eng.cfg.n_embd;

        unsafe {
            let ms = &mut *self.h_mtp_step;
            ms.ctrl[0] = seq;
            for bi in 0..batch {
                ms.positions[bi] = (start_pos + bi) as i32;
                let tid = (tokens[bi].max(0) as usize).min(eng.cfg.n_vocab - 1);
                let row_ptr = eng.token_embd_ram.ptr.add(tid * eng.token_embd_row_bytes);
                fg_cpu_dequant_q4k_row(row_ptr, ms.tok_emb.as_mut_ptr().add(bi * n_embd), n_embd as i32);
            }
            fg_cuda_graph_launch(self.graph_mtp[idx], eng.stream);

            let mut n_hot = 0i32;
            let mut n_cold = 0i32;
            let mut all_eids = [-1i32; 64];
            fg_cpu_doorbell_run_layer_batch(
                self.h_mtp_db as *mut c_void, seq,
                self.gate_up_exps.ptr, self.gate_up_exp_bytes,
                self.down_exps.ptr, self.down_exp_bytes, self.down_qtype,
                n_embd as i32, eng.cfg.n_ff_exp as i32,
                &mut n_hot, &mut n_cold, all_eids.as_mut_ptr(),
                std::ptr::null_mut(), std::ptr::null_mut(),
            );
            fg_cuda_stream_sync(eng.stream);
            (*self.h_mtp_step).out_tok
        }
    }

    pub fn acceptance_rate_pct(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            100.0 * self.total_accepted as f64 / self.total_drafted as f64
        }
    }

    pub fn avg_tokens_per_cycle(&self) -> f64 {
        if self.verify_cycles == 0 {
            1.0
        } else {
            (self.total_accepted + self.verify_cycles) as f64 / self.verify_cycles as f64
        }
    }
}

impl Drop for MtpHead {
    fn drop(&mut self) {
        for g in &mut self.graph_mtp {
            if !g.is_null() {
                unsafe { fg_cuda_graph_destroy(*g) };
                *g = std::ptr::null_mut();
            }
        }
        if !self.h_mtp_db.is_null() {
            unsafe { fg_cuda_free_host(self.h_mtp_db as *mut c_void) };
        }
        if !self.h_mtp_step.is_null() {
            unsafe { fg_cuda_free_host(self.h_mtp_step as *mut c_void) };
        }
    }
}
