use std::ffi::c_void;

#[repr(C)]
#[derive(Default, Debug)]
pub struct GpuBenchResult {
    pub gddr_gbps: f64,
    pub pcie_h2d_gbps: f64,
    pub pcie_d2h_gbps: f64,
    pub sync_latency_us: f64,
    pub doorbell_rtt_us: f64,
    pub vram_free_mb: usize,
    pub vram_total_mb: usize,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct CpuBenchResult {
    pub ddr4_6t_gbps: f64,
    pub ddr4_12t_gbps: f64,
    pub avx2_q4_dot_gbps: f64,
    pub barrier_us: f64,
}

extern "C" {
    pub fn fg_bench_gpu(res: *mut GpuBenchResult) -> i32;
    pub fn fg_bench_cpu(res: *mut CpuBenchResult) -> i32;

    pub fn fg_cuda_malloc(bytes: usize) -> *mut c_void;
    pub fn fg_cuda_free(ptr: *mut c_void);
    pub fn fg_cuda_malloc_host(bytes: usize) -> *mut c_void;
    pub fn fg_cuda_malloc_mapped(bytes: usize, dev_ptr_out: *mut *mut c_void) -> *mut c_void;
    pub fn fg_cuda_free_host(ptr: *mut c_void);
    pub fn fg_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn fg_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn fg_cuda_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn fg_cuda_memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    pub fn fg_cuda_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    pub fn fg_cuda_memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    pub fn fg_cuda_memset(dst: *mut c_void, val: i32, bytes: usize) -> i32;
    pub fn fg_cuda_stream_create() -> *mut c_void;
    pub fn fg_cuda_stream_destroy(s: *mut c_void);
    pub fn fg_cuda_stream_sync(s: *mut c_void) -> i32;
    pub fn fg_cuda_stream_query(s: *mut c_void) -> i32;
    pub fn fg_cuda_device_sync() -> i32;
    pub fn fg_cuda_mem_info(free_b: *mut usize, total_b: *mut usize);

    pub fn fg_cuda_init_graph_scratch(max_batch: i32, max_ctx: i32);
    pub fn fg_cuda_graph_begin_capture(stream: *mut c_void);
    pub fn fg_cuda_graph_end_capture(stream: *mut c_void) -> *mut c_void;
    pub fn fg_cuda_graph_launch(graph_exec: *mut c_void, stream: *mut c_void) -> i32;
    pub fn fg_cuda_graph_destroy(graph_exec: *mut c_void);

    pub fn fq_cuda_quantize_q81(
        x: *const f32, out_q81: *mut c_void, in_dim: i32, rows: i32, stream: *mut c_void,
    );
    pub fn fg_cuda_gemv(
        qtype: i32, w: *const c_void, x: *const f32, y: *mut f32,
        out_dim: i32, in_dim: i32, batch: i32, stream: *mut c_void,
    );
    pub fn fg_cuda_gemv_q81(
        qtype: i32, w: *const c_void, xq: *const c_void, y: *mut f32,
        out_dim: i32, in_dim: i32, batch: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_lm_head_lora_r1(
        h: *const f32,
        lora_a: *const f32,
        lora_b: *const f32,
        dot_scratch: *mut f32,
        logits: *mut f32,
        n_embd: i32,
        n_vocab: i32,
        batch: i32,
        scale: f32,
        stream: *mut c_void,
    );
    pub fn fq_cuda_shexp_gate_up_silu_q4k(
        w_gate: *const c_void, w_up: *const c_void, x: *const f32, out: *mut f32,
        out_dim: i32, in_dim: i32, batch: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_shexp_gate_up_silu_q4k_q81(
        w_gate: *const c_void, w_up: *const c_void, xq: *const c_void, out: *mut f32,
        out_dim: i32, in_dim: i32, batch: i32, stream: *mut c_void,
    );

    // Hyper-Connections
    pub fn fq_cuda_hc_mix_fused_q80_b1(
        res_hc: *const f32, w_norm: *const f32,
        w_down_q80: *const c_void, down_out_dim: i32,
        w_up_q80: *const c_void,
        xn_buf: *mut f32, lo_buf: *mut f32, inject_out: *mut f32, mixed_out: *mut f32,
        n_embd: i32, hc: i32, hc_lr: i32, eps: f32, stream: *mut c_void,
    );
    pub fn fq_cuda_hc_mix_fused_q80_batch(
        res_hc: *const f32, w_norm: *const f32,
        w_down_q80: *const c_void, down_out_dim: i32,
        w_up_q80: *const c_void,
        xn_buf: *mut f32, lo_buf: *mut f32, inject_out: *mut f32, mixed_out: *mut f32,
        n_embd: i32, hc: i32, hc_lr: i32, batch: i32, eps: f32, stream: *mut c_void,
    );
    pub fn fq_cuda_hc_init(
        tok_emb: *const f32, res_hc: *mut f32, n_embd: i32, hc: i32, batch: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_hc_group_rmsnorm(
        res_hc: *const f32, w_norm: *const f32, xn_out: *mut f32,
        n_embd: i32, hc: i32, batch: i32, eps: f32, stream: *mut c_void,
    );
    pub fn fq_cuda_hc_down_silu_split(
        lo_inject: *const f32, lo_out: *mut f32, inject_out: *mut f32,
        hc_lr: i32, hc: i32, batch: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_hc_pre_gated(
        xn: *const f32, gate: *const f32, mixed_out: *mut f32,
        n_embd: i32, hc: i32, batch: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_hc_combine(
        res_hc: *mut f32, block_out: *const f32, inject: *const f32,
        n_embd: i32, hc: i32, batch: i32, stream: *mut c_void,
    );

    // PLE / Engram (blk.1)
    pub fn fq_cuda_wait_ple_ready(
        d_ctrl_ptr: *const c_void, d_ple_ready_ptr: *const c_void, stream: *mut c_void,
    );
    pub fn fq_cuda_ple_gate_and_norm(
        ple_key: *const f32, ple_val: *const f32, res_hc: *const f32,
        w_norm_key: *const f32, w_norm_query: *const f32, w_norm_conv: *const f32,
        gated_out: *mut f32, norm_conv_out: *mut f32,
        n_embd: i32, hc: i32, batch: i32, eps: f32, stream: *mut c_void,
    );
    pub fn fq_cuda_ple_dilated_conv_add(
        norm_conv_in: *const f32, gated_in: *const f32, conv_w_bf16: *const c_void,
        conv_hist: *mut f32, res_hc: *mut f32,
        hc_dim: i32, batch: i32, commit_state: i32, stream: *mut c_void,
    );

    // Gated DeltaNet
    pub fn fq_cuda_gdn_forward(
        qkvz: *const f32, ba: *const f32,
        conv_w: *const f32, dt_bias: *const f32, ssm_a: *const f32, ssm_norm_w: *const f32,
        conv_hist: *mut f32, ssm_state: *mut f32,
        q_buf: *mut f32, k_buf: *mut f32, v_buf: *mut f32,
        beta_buf: *mut f32, g_buf: *mut f32, gdn_out: *mut f32, final_out: *mut f32,
        batch: i32, eps: f32, commit_state: i32, stream: *mut c_void,
    );

    // Qwen Sparse Attention (QSA)
    pub fn fq_cuda_qsa_q_norm_rope_split(
        q_full: *const f32, q_norm_w: *const f32, positions: *const i32,
        q_out: *mut f32, gate_out: *mut f32,
        n_head: i32, head_dim: i32, rope_dims: i32, batch: i32, eps: f32, freq_base: f32, stream: *mut c_void,
    );
    pub fn fq_cuda_qsa_kv_store_q8(
        k_in: *const f32, v_in: *const f32, k_norm_w: *const f32, positions: *const i32,
        k_cache: *mut c_void, v_cache: *mut c_void,
        n_head_kv: i32, head_dim: i32, rope_dims: i32, cache_cap: i32,
        batch: i32, eps: f32, freq_base: f32, stream: *mut c_void,
    );
    pub fn fq_cuda_qsa_indexer_and_attn(
        q: *const f32, gate: *const f32,
        k_cache: *const c_void, v_cache: *const c_void,
        idx_q: *mut f32, idx_k_raw: *const f32,
        idx_q_norm: *const f32, idx_k_norm: *const f32,
        idx_k_raw_cache: *mut c_void, idx_k_pool_cache: *mut c_void,
        positions: *const i32, out: *mut f32,
        n_head: i32, n_head_kv: i32, head_dim: i32, rope_dims: i32, cache_cap: i32,
        top_k_blocks: i32, batch: i32, eps: f32, freq_base: f32, stream: *mut c_void,
    );

    // MoE 256 Top-8 + Doorbell + Shared Expert
    pub fn fq_cuda_router_top8_256(
        logits: *const f32, out_ids: *mut i32, out_weights: *mut f32, batch: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_router_doorbell_256(
        logits: *const f32, layer_slot_table: *const i32, d_moe_in: *const f32,
        d_hot_slots: *mut i32, d_hot_weights: *mut f32, d_db_layer: *mut c_void, d_seq_ptr: *const c_void,
        dim: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_moe_hot_experts(
        vram_gate_up_pool: *const c_void, gate_up_slot_stride: usize,
        vram_down_pool: *const c_void, down_slot_stride: usize, down_qtype: i32,
        x: *const f32, hot_slots: *const i32, exp_weights: *const f32,
        mid_buf: *mut f32, out_buf: *mut f32, n_embd: i32, n_ff: i32, batch: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_moe_hot_experts_q81(
        vram_gate_up_pool: *const c_void, gate_up_slot_stride: usize,
        vram_down_pool: *const c_void, down_slot_stride: usize, down_qtype: i32,
        xq: *const c_void, hot_slots: *const i32, exp_weights: *const f32,
        mid_buf: *mut f32, out_buf: *mut f32, n_embd: i32, n_ff: i32, batch: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_shexp_gate_scalar(
        shexp_gate_w: *const f32, x: *const f32, gate_out: *mut f32,
        n_embd: i32, batch: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_merge_moe_hc_combine(
        res_hc: *mut f32, shexp_out: *const f32, shexp_g: *const f32,
        moe_hot: *const f32, moe_cold: *const f32, inject: *const f32,
        n_embd: i32, hc: i32, batch: i32, has_hot: i32, has_cold: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_merge_moe_doorbell_hc_combine(
        res_hc: *mut f32, shexp_out: *const f32, shexp_g: *const f32,
        moe_hot: *const f32, d_db_layer: *mut c_void, inject: *const f32,
        n_embd: i32, hc: i32, d_seq_ptr: *const c_void, stream: *mut c_void,
    );
    pub fn fq_cuda_mtp_enorm_hnorm_concat(
        tok_emb: *const f32, h_trunk: *const f32, w_enorm: *const f32, w_hnorm: *const f32,
        out_concat: *mut f32, n_embd: i32, hc: i32, batch: i32, eps: f32, stream: *mut c_void,
    );

    // Sampler & Doorbell stride
    pub fn fg_cuda_sample_gumbel(
        logits: *const f32, d_ctrl_ptr: *const c_void, out_id: *mut i32, vocab: i32, stream: *mut c_void,
    );
    pub fn fg_cuda_argmax_batch(
        logits: *const f32, out_ids: *mut i32, vocab: i32, batch: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_ple_commit_replay(
        saved_nc: *const f32, conv_hist: *mut f32, hc_dim: i32, n_accepted: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_gdn_commit_replay(
        saved_qkvz: *const f32, saved_k: *const f32, saved_v: *const f32,
        saved_g: *const f32, saved_beta: *const f32,
        conv_hist: *mut f32, ssm_state: *mut f32, n_accepted: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_router_doorbell_batch_256(
        logits: *const f32, layer_slot_table: *const i32, d_moe_in: *const f32,
        d_hot_slots: *mut i32, d_hot_weights: *mut f32, d_db_layer: *mut c_void, d_seq_ptr: *const c_void,
        dim: i32, batch: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_merge_moe_doorbell_batch_hc_combine(
        res_hc: *mut f32, shexp_out: *const f32, shexp_g: *const f32,
        moe_hot: *const f32, d_db_layer: *mut c_void, inject: *const f32,
        n_embd: i32, hc: i32, batch: i32, d_seq_ptr: *const c_void, stream: *mut c_void,
    );
    pub fn fg_batch_doorbell_layer_stride() -> usize;
    pub fn fg_doorbell_layer_stride() -> usize;

    // CPU MoE Spin Pool & Helpers
    pub fn fg_cpu_pool_init();
    pub fn fg_cpu_pool_shutdown();
    pub fn fg_cpu_moe_forward(
        gate_up_base: *const u8, gate_up_exp_bytes: usize,
        down_base: *const u8, down_exp_bytes: usize, down_qtype: i32,
        x_batch: *const f32, exp_ids: *const i32, exp_weights: *const f32,
        out_batch: *mut f32, batch: i32, n_embd: i32, n_ff: i32,
    );
    pub fn fg_cpu_doorbell_run_layer(
        h_db_layer: *mut c_void, seq: u32,
        gate_up_base: *const u8, gate_up_exp_bytes: usize,
        down_base: *const u8, down_exp_bytes: usize, down_qtype: i32,
        n_embd: i32, n_ff: i32,
        out_n_hot: *mut i32, out_n_cold: *mut i32, out_all_eids_8: *mut i32,
        out_wait_us: *mut f64, out_work_us: *mut f64,
    );
    pub fn fg_cpu_doorbell_run_layer_batch(
        h_db_layer: *mut c_void, seq: u32,
        gate_up_base: *const u8, gate_up_exp_bytes: usize,
        down_base: *const u8, down_exp_bytes: usize, down_qtype: i32,
        n_embd: i32, n_ff: i32,
        out_n_hot: *mut i32, out_n_cold: *mut i32, out_all_eids_32: *mut i32,
        out_wait_us: *mut f64, out_work_us: *mut f64,
    );
    pub fn fg_cpu_dequant_q4k_row(row_ptr: *const u8, out: *mut f32, n_embd: i32);
    pub fn fg_cpu_pack_interleaved_gate_up(
        gate_base: *const u8, up_base: *const u8, dst_base: *mut u8,
        n_expert: i32, n_ff: i32, row_bytes: usize,
    );
    pub fn fg_alloc_aligned(bytes: usize) -> *mut c_void;
    pub fn fg_free_aligned(ptr: *mut c_void);
    pub fn fq_cuda_dflash_rmsnorm(
        x: *const f32, w: *const f32, y: *mut f32, n_embd: i32, batch: i32, eps: f32, stream: *mut c_void,
    );
    pub fn fq_cuda_dflash_conv_prepare(
        coeffs: *const f32, x: *const f32, base: *const f32, y: *mut f32, d1_out: *mut f32,
        batch: i32, block_size: i32, h: i32, n_groups: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_dflash_conv_finish_add_rmsnorm(
        x: *const f32, d1: *const f32, base: *const f32, residual: *const f32, w: *const f32,
        y_norm: *mut f32, res_out: *mut f32, batch: i32, block_size: i32, h: i32, n_groups: i32, eps: f32, stream: *mut c_void,
    );
    pub fn fq_cuda_dflash_qk_norm_rope(
        q: *mut f32, k: *mut f32, v: *const f32, q_nw: *const f32, k_nw: *const f32,
        k_cache: *mut f32, v_cache: *mut f32, start_pos: i32, window: i32, batch: i32, eps: f32, rope_theta: f32, stream: *mut c_void,
    );
    pub fn fq_cuda_dflash_gqa_attn(
        q: *const f32, k_blk: *const f32, v_blk: *const f32,
        k_cache: *const f32, v_cache: *const f32, out: *mut f32,
        ctx_start: i32, ctx_end: i32, window: i32, block_len: i32, stream: *mut c_void,
    );
    pub fn fq_cuda_dflash_silu_mul(gate: *const f32, up: *const f32, out: *mut f32, n: i32, stream: *mut c_void);
    pub fn fq_cuda_dflash_row_topk16(
        logits: *const f32, out_ids: *mut i32, out_vals: *mut f32, n_vocab: i32, batch: i32, stream: *mut c_void,
    );
}

pub struct CudaBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

impl CudaBuf {
    pub fn alloc(bytes: usize) -> anyhow::Result<Self> {
        let ptr = unsafe { fg_cuda_malloc(bytes) };
        if ptr.is_null() {
            anyhow::bail!("cudaMalloc failed for {} bytes ({:.2} MB)", bytes, bytes as f64 / 1048576.0);
        }
        Ok(Self { ptr, bytes })
    }

    pub fn alloc_zero(bytes: usize) -> anyhow::Result<Self> {
        let b = Self::alloc(bytes)?;
        unsafe { fg_cuda_memset(b.ptr, 0, bytes) };
        Ok(b)
    }

    pub fn copy_from_host(&self, src: &[u8]) -> anyhow::Result<()> {
        assert!(src.len() <= self.bytes);
        let rc = unsafe { fg_cuda_memcpy_h2d(self.ptr, src.as_ptr() as *const c_void, src.len()) };
        if rc != 0 {
            anyhow::bail!("cudaMemcpy H2D failed");
        }
        Ok(())
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> anyhow::Result<()> {
        assert!(dst.len() <= self.bytes);
        let rc = unsafe { fg_cuda_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len()) };
        if rc != 0 {
            anyhow::bail!("cudaMemcpy D2H failed");
        }
        Ok(())
    }

    pub fn zero(&self) {
        unsafe { fg_cuda_memset(self.ptr, 0, self.bytes) };
    }

    pub fn as_f32(&self) -> *mut f32 {
        self.ptr as *mut f32
    }

    pub fn as_i32(&self) -> *mut i32 {
        self.ptr as *mut i32
    }
}

impl Drop for CudaBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { fg_cuda_free(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct PinnedBuf {
    pub ptr: *mut u8,
    pub bytes: usize,
}

impl PinnedBuf {
    pub fn alloc(bytes: usize) -> anyhow::Result<Self> {
        let ptr = unsafe { fg_cuda_malloc_host(bytes) } as *mut u8;
        if ptr.is_null() {
            anyhow::bail!("cudaHostAlloc failed for {} bytes", bytes);
        }
        Ok(Self { ptr, bytes })
    }

    pub fn as_f32_slice(&self, len: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const f32, len) }
    }

    pub fn as_f32_mut(&mut self, len: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, len) }
    }

    pub fn as_i32_slice(&self, len: usize) -> &[i32] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const i32, len) }
    }

    pub fn as_i32_mut(&mut self, len: usize) -> &mut [i32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut i32, len) }
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { fg_cuda_free_host(self.ptr as *mut c_void) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct AlignedRamBuf {
    pub ptr: *mut u8,
    pub bytes: usize,
}

impl AlignedRamBuf {
    pub fn alloc(bytes: usize) -> anyhow::Result<Self> {
        let ptr = unsafe { fg_alloc_aligned(bytes) } as *mut u8;
        if ptr.is_null() {
            anyhow::bail!("_aligned_malloc failed for {} bytes", bytes);
        }
        Ok(Self { ptr, bytes })
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
    }
}

impl Drop for AlignedRamBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { fg_free_aligned(self.ptr as *mut c_void) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
