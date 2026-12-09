use crate::ffi::*;
use anyhow::Result;
use std::ffi::c_void;

pub const N_EXPERTS: usize = 256;

/// Elastic VRAM Hot-Expert Cache for Qwen4-35B-A3B (40 layers x 256 experts = 10,240 experts).
/// Manages TWO zero-fragmentation VRAM slab pools:
///   - Pool Q6 (for layers whose ffn_down_exps is Q6_K: 1.99 MB / expert)
///   - Pool Q4 (for layers whose ffn_down_exps is Q4_K: 1.73 MB / expert)
pub struct ExpertPool {
    pub qtype: i32,
    pub n_slots: usize,
    pub gate_up_stride: usize,
    pub down_stride: usize,
    pub vram_gate_up: CudaBuf,
    pub vram_down: CudaBuf,

    pub slot_owner: Vec<Option<(usize, usize)>>,
    pub slot_free_head: usize,
}

#[derive(Clone, Copy)]
pub struct ExpertMeta {
    pub slot: i32, // >= 0 live in VRAM, -1 cold in RAM, -2 async DMA in-flight
    pub score: f32,
    pub last_step: u64,
}

struct PendingPromo {
    pool_is_q6: bool,
    slot: usize,
    layer: usize,
    eid: usize,
}

pub struct ElasticExpertCache {
    pub pool_q6: ExpertPool,
    pub pool_q4: ExpertPool,
    pub meta: Vec<[ExpertMeta; N_EXPERTS]>, // [n_layer][256]
    pub layer_is_q6: Vec<bool>,

    pub copy_stream: *mut c_void,
    pub h_stage_gu: PinnedBuf,
    pub h_stage_dn: PinnedBuf,
    pending: Option<PendingPromo>,

    pub step: u64,
    pub total_lookups: u64,
    pub vram_hits: u64,
    pub promotions: u64,
}

impl Drop for ElasticExpertCache {
    fn drop(&mut self) {
        if !self.copy_stream.is_null() {
            unsafe {
                fg_cuda_stream_sync(self.copy_stream);
                fg_cuda_stream_destroy(self.copy_stream);
            }
            self.copy_stream = std::ptr::null_mut();
        }
    }
}

impl ElasticExpertCache {
    pub fn new(
        layer_is_q6: Vec<bool>,
        gate_up_exp_bytes: usize,
        down_q6_exp_bytes: usize,
        down_q4_exp_bytes: usize,
        budget_mb: usize,
    ) -> Result<Self> {
        let n_layer = layer_is_q6.len();
        let n_q6_layers = layer_is_q6.iter().filter(|&&b| b).count();
        let n_q4_layers = n_layer - n_q6_layers;

        let q6_slot_bytes = gate_up_exp_bytes + down_q6_exp_bytes;
        let q4_slot_bytes = gate_up_exp_bytes + down_q4_exp_bytes;

        let budget_bytes = budget_mb * 1024 * 1024;
        let q6_weight = (n_q6_layers as f64) * (q6_slot_bytes as f64);
        let q4_weight = (n_q4_layers as f64) * (q4_slot_bytes as f64);
        let q6_frac = if n_q6_layers == 0 {
            0.0
        } else {
            q6_weight / (q6_weight + q4_weight).max(1.0)
        };

        let n_slots_q6 = if n_q6_layers == 0 {
            0
        } else {
            ((budget_bytes as f64 * q6_frac) as usize) / q6_slot_bytes
        };
        let n_slots_q4 = if n_q4_layers == 0 {
            0
        } else {
            budget_bytes.saturating_sub(n_slots_q6 * q6_slot_bytes) / q4_slot_bytes
        };

        let vram_gu_q6 = CudaBuf::alloc((n_slots_q6 * gate_up_exp_bytes).max(64))?;
        let vram_dn_q6 = CudaBuf::alloc((n_slots_q6 * down_q6_exp_bytes).max(64))?;
        let vram_gu_q4 = CudaBuf::alloc((n_slots_q4 * gate_up_exp_bytes).max(64))?;
        let vram_dn_q4 = CudaBuf::alloc((n_slots_q4 * down_q4_exp_bytes).max(64))?;

        let copy_stream = unsafe { fg_cuda_stream_create() };
        let h_stage_gu = PinnedBuf::alloc(gate_up_exp_bytes)?;
        let h_stage_dn = PinnedBuf::alloc(down_q6_exp_bytes.max(down_q4_exp_bytes).max(64))?;

        let total_slots = n_slots_q6 + n_slots_q4;
        let total_exps = n_layer * N_EXPERTS;
        let used_mb = (n_slots_q6 * q6_slot_bytes + n_slots_q4 * q4_slot_bytes) as f64 / 1048576.0;
        println!(
            "Elastic VRAM Expert Cache: {} slots ({} Q6_K + {} Q4_K = {:.1}% of {} experts, {:.1} MB VRAM)",
            total_slots,
            n_slots_q6,
            n_slots_q4,
            100.0 * total_slots as f64 / total_exps.max(1) as f64,
            total_exps,
            used_mb,
        );

        let init_meta = ExpertMeta { slot: -1, score: 0.0, last_step: 0 };
        Ok(Self {
            pool_q6: ExpertPool {
                qtype: 14,
                n_slots: n_slots_q6,
                gate_up_stride: gate_up_exp_bytes,
                down_stride: down_q6_exp_bytes,
                vram_gate_up: vram_gu_q6,
                vram_down: vram_dn_q6,
                slot_owner: vec![None; n_slots_q6],
                slot_free_head: 0,
            },
            pool_q4: ExpertPool {
                qtype: 12,
                n_slots: n_slots_q4,
                gate_up_stride: gate_up_exp_bytes,
                down_stride: down_q4_exp_bytes,
                vram_gate_up: vram_gu_q4,
                vram_down: vram_dn_q4,
                slot_owner: vec![None; n_slots_q4],
                slot_free_head: 0,
            },
            meta: vec![[init_meta; N_EXPERTS]; n_layer],
            layer_is_q6,
            copy_stream,
            h_stage_gu,
            h_stage_dn,
            pending: None,
            step: 0,
            total_lookups: 0,
            vram_hits: 0,
            promotions: 0,
        })
    }

    pub fn pool_for_layer(&self, layer: usize) -> &ExpertPool {
        if self.layer_is_q6[layer] { &self.pool_q6 } else { &self.pool_q4 }
    }

    pub fn has_free_slots_for_layer(&self, layer: usize) -> bool {
        let pool = self.pool_for_layer(layer);
        pool.slot_free_head < pool.n_slots
    }

    pub fn poll_pending_promo(&mut self) -> bool {
        if self.pending.is_some() {
            let done = unsafe { fg_cuda_stream_query(self.copy_stream) } == 0;
            if done {
                let p = self.pending.take().unwrap();
                let pool = if p.pool_is_q6 { &mut self.pool_q6 } else { &mut self.pool_q4 };
                pool.slot_owner[p.slot] = Some((p.layer, p.eid));
                self.meta[p.layer][p.eid].slot = p.slot as i32;
                self.promotions += 1;
                return true;
            }
        }
        false
    }

    pub fn sync_pending_promo(&mut self) {
        if self.pending.is_some() {
            unsafe { fg_cuda_stream_sync(self.copy_stream) };
            self.poll_pending_promo();
        }
    }

    pub fn on_token_step(&mut self) {
        self.step += 1;
        if self.step % 32 == 0 {
            for l in 0..self.meta.len() {
                for e in 0..N_EXPERTS {
                    self.meta[l][e].score *= 0.90;
                }
            }
        }
    }

    pub fn record_doorbell_routing(&mut self, layer: usize, all_eids: &[i32]) -> Option<usize> {
        let step = self.step;
        let mut best_miss: Option<(usize, f32)> = None;
        for &eid_i in all_eids {
            if eid_i < 0 || eid_i >= N_EXPERTS as i32 { continue; }
            let eid = eid_i as usize;
            self.total_lookups += 1;
            let m = &mut self.meta[layer][eid];
            m.score += 1.0;
            m.last_step = step;
            if m.slot >= 0 {
                self.vram_hits += 1;
            } else if m.slot == -1 {
                let sc = m.score;
                if best_miss.map_or(true, |(_, bs)| sc > bs) {
                    best_miss = Some((eid, sc));
                }
            }
        }
        best_miss.map(|(e, _)| e)
    }

    pub fn partition_and_score(
        &mut self,
        layer: usize,
        exp_ids: &[i32],
        hot_slots_out: &mut [i32],
        cold_ids_out: &mut [i32],
    ) -> (usize, usize, Option<usize>) {
        self.poll_pending_promo();
        let step = self.step;
        let mut n_hot = 0usize;
        let mut n_cold = 0usize;
        let mut best_miss: Option<(usize, f32)> = None;

        for i in 0..exp_ids.len() {
            let eid = exp_ids[i] as usize;
            self.total_lookups += 1;
            let m = &mut self.meta[layer][eid];
            m.score += 1.0;
            m.last_step = step;

            if m.slot >= 0 {
                hot_slots_out[i] = m.slot;
                cold_ids_out[i] = -1;
                n_hot += 1;
                self.vram_hits += 1;
            } else {
                hot_slots_out[i] = -1;
                cold_ids_out[i] = eid as i32;
                n_cold += 1;
                if m.slot == -1 {
                    let sc = m.score;
                    if best_miss.map_or(true, |(_, bs)| sc > bs) {
                        best_miss = Some((eid, sc));
                    }
                }
            }
        }
        (n_hot, n_cold, best_miss.map(|(e, _)| e))
    }

    pub fn try_promote_async(
        &mut self,
        layer: usize,
        eid: usize,
        ram_gate_up_base: *const u8,
        ram_down_base: *const u8,
    ) -> bool {
        self.poll_pending_promo();
        if self.pending.is_some() {
            return false;
        }
        if self.meta[layer][eid].slot != -1 {
            return false;
        }

        let pool_is_q6 = self.layer_is_q6[layer];
        let cand_score = self.meta[layer][eid].score;

        let chosen_slot: Option<(usize, Option<(usize, usize)>)> = {
            let pool = if pool_is_q6 { &self.pool_q6 } else { &self.pool_q4 };
            if pool.n_slots == 0 {
                return false;
            }
            if pool.slot_free_head < pool.n_slots {
                Some((pool.slot_free_head, None))
            } else {
                let mut worst_slot = 0usize;
                let mut worst_score = f32::MAX;
                let mut worst_owner: Option<(usize, usize)> = None;
                for s in 0..pool.n_slots {
                    if let Some((ol, oe)) = pool.slot_owner[s] {
                        let m = &self.meta[ol][oe];
                        let age = self.step.saturating_sub(m.last_step) as f32;
                        let eff = m.score / (1.0 + age * 0.005);
                        if eff < worst_score {
                            worst_score = eff;
                            worst_slot = s;
                            worst_owner = Some((ol, oe));
                        }
                    }
                }
                if cand_score >= 3.0 && cand_score > worst_score + 2.0 {
                    Some((worst_slot, worst_owner))
                } else {
                    None
                }
            }
        };

        let (slot, old_owner) = match chosen_slot {
            Some(x) => x,
            None => return false,
        };

        if let Some((ol, oe)) = old_owner {
            self.meta[ol][oe].slot = -1;
        }
        {
            let pool = if pool_is_q6 { &mut self.pool_q6 } else { &mut self.pool_q4 };
            if slot == pool.slot_free_head && pool.slot_free_head < pool.n_slots {
                pool.slot_free_head += 1;
            }
            pool.slot_owner[slot] = None;
        }
        self.meta[layer][eid].slot = -2;

        let (gu_stride, dn_stride, vram_gu_ptr, vram_dn_ptr) = {
            let pool = if pool_is_q6 { &self.pool_q6 } else { &self.pool_q4 };
            (
                pool.gate_up_stride,
                pool.down_stride,
                pool.vram_gate_up.ptr as *mut u8,
                pool.vram_down.ptr as *mut u8,
            )
        };

        unsafe {
            std::ptr::copy_nonoverlapping(
                ram_gate_up_base.add(eid * gu_stride),
                self.h_stage_gu.ptr,
                gu_stride,
            );
            std::ptr::copy_nonoverlapping(
                ram_down_base.add(eid * dn_stride),
                self.h_stage_dn.ptr,
                dn_stride,
            );
            fg_cuda_memcpy_h2d_async(
                vram_gu_ptr.add(slot * gu_stride) as *mut c_void,
                self.h_stage_gu.ptr as *const c_void,
                gu_stride,
                self.copy_stream,
            );
            fg_cuda_memcpy_h2d_async(
                vram_dn_ptr.add(slot * dn_stride) as *mut c_void,
                self.h_stage_dn.ptr as *const c_void,
                dn_stride,
                self.copy_stream,
            );
        }

        self.pending = Some(PendingPromo {
            pool_is_q6,
            slot,
            layer,
            eid,
        });
        true
    }

    pub fn promote_sync(
        &mut self,
        layer: usize,
        eid: usize,
        ram_gate_up_base: *const u8,
        ram_down_base: *const u8,
    ) -> bool {
        self.sync_pending_promo();
        let started = self.try_promote_async(layer, eid, ram_gate_up_base, ram_down_base);
        if started {
            self.sync_pending_promo();
        }
        started
    }

    pub fn hit_rate_pct(&self) -> f64 {
        if self.total_lookups == 0 {
            0.0
        } else {
            100.0 * self.vram_hits as f64 / self.total_lookups as f64
        }
    }

    pub fn fill_slot_table(&self, dst: &mut [i32]) {
        let n_layer = self.meta.len();
        debug_assert!(dst.len() >= n_layer * N_EXPERTS);
        for l in 0..n_layer {
            let base = l * N_EXPERTS;
            for e in 0..N_EXPERTS {
                let s = self.meta[l][e].slot;
                dst[base + e] = if s >= 0 { s } else { -1 };
            }
        }
    }

    /// Instantly free the ~3.8 GB hot-expert VRAM slab pools (`cudaFree`, ~1 ms) while keeping
    /// `slot_owner` and `meta` intact so we can temporarily run a GPU translator in VRAM.
    pub fn suspend_vram(&mut self) -> Result<()> {
        self.sync_pending_promo();
        self.pool_q6.vram_gate_up = CudaBuf::alloc(64)?;
        self.pool_q6.vram_down = CudaBuf::alloc(64)?;
        self.pool_q4.vram_gate_up = CudaBuf::alloc(64)?;
        self.pool_q4.vram_down = CudaBuf::alloc(64)?;
        Ok(())
    }

    /// Re-allocate the hot-expert VRAM slab pools and re-upload every previously cached expert
    /// from System RAM over PCIe (~0.35s for 3.8 GB), restoring 100% cache warmth.
    pub fn resume_vram<F>(&mut self, get_ram_ptrs: F) -> Result<()>
    where
        F: Fn(usize) -> (*const u8, *const u8),
    {
        self.pool_q6.vram_gate_up = CudaBuf::alloc((self.pool_q6.n_slots * self.pool_q6.gate_up_stride).max(64))?;
        self.pool_q6.vram_down = CudaBuf::alloc((self.pool_q6.n_slots * self.pool_q6.down_stride).max(64))?;
        self.pool_q4.vram_gate_up = CudaBuf::alloc((self.pool_q4.n_slots * self.pool_q4.gate_up_stride).max(64))?;
        self.pool_q4.vram_down = CudaBuf::alloc((self.pool_q4.n_slots * self.pool_q4.down_stride).max(64))?;

        let stream = self.copy_stream;
        let restore_pool = |pool: &ExpertPool| {
            for (slot, owner) in pool.slot_owner.iter().enumerate() {
                if let Some((layer, eid)) = *owner {
                    let (ram_gu, ram_dn) = get_ram_ptrs(layer);
                    unsafe {
                        let src_gu = ram_gu.add(eid * pool.gate_up_stride) as *const c_void;
                        let dst_gu = (pool.vram_gate_up.ptr as *mut u8).add(slot * pool.gate_up_stride) as *mut c_void;
                        fg_cuda_memcpy_h2d_async(dst_gu, src_gu, pool.gate_up_stride, stream);

                        let src_dn = ram_dn.add(eid * pool.down_stride) as *const c_void;
                        let dst_dn = (pool.vram_down.ptr as *mut u8).add(slot * pool.down_stride) as *mut c_void;
                        fg_cuda_memcpy_h2d_async(dst_dn, src_dn, pool.down_stride, stream);
                    }
                }
            }
        };

        restore_pool(&self.pool_q6);
        restore_pool(&self.pool_q4);
        unsafe { fg_cuda_stream_sync(stream) };
        Ok(())
    }
}
