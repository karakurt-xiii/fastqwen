use crate::engine::Gemma4Engine;
use anyhow::Result;
use std::time::Instant;

/// Zero-cost N-gram Prompt & Generation Lookup (searches recent history for matching 3-gram or 2-gram suffix).
pub fn ngram_propose(history: &[i32], max_k: usize) -> Vec<i32> {
    let n = history.len();
    if n < 4 || max_k == 0 {
        return Vec::new();
    }
    // Try 3-gram match first (high accuracy), then 2-gram
    for gram in [3usize, 2usize] {
        if n <= gram + 1 { continue; }
        let pat = &history[n - gram..n];
        // Search backwards (most recent match wins!)
        let mut i = n - gram - 1;
        loop {
            if &history[i..i + gram] == pat {
                let start = i + gram;
                let take = max_k.min(n - start);
                if take > 0 {
                    return history[start..start + take].to_vec();
                }
            }
            if i == 0 { break; }
            i -= 1;
        }
    }
    Vec::new()
}

#[derive(Default)]
pub struct SpecStats {
    pub cycles: u64,
    pub total_accepted: u64,
    pub total_drafted: u64,
    pub ngram_cycles: u64,
    pub shadow_cycles: u64,
    pub draft_sec: f64,
    pub verify_sec: f64,
}

/// Runs ONE speculative decode cycle (100% mathematically lossless greedy verification!):
/// - Given `cur_tok` at `pos` (already verified, NOT yet fed into KV cache at `pos`):
///   1. Proposes `draft_k` speculative tokens via:
///      - Zero-cost N-gram Lookup first (if `use_ngram` and >= 2 tokens matched!)
///      - Otherwise, ZERO-CPU-SYNC VRAM-Only Shadow Draft (`forward_shadow_draft` with `draft_topk`)!
///   2. Verifies `[cur_tok, d_0, d_1, ..., d_{k-1}]` in ONE batched exact full-8-expert pass (`forward_verify_batch`)!
///   3. Accepts all matching tokens + 1 guaranteed bonus token from the exact target model!
/// Returns `(emitted_tokens, next_cur_tok, new_pos)`.
pub fn speculative_step(
    eng: &mut Gemma4Engine,
    history: &mut Vec<i32>,
    cur_tok: i32,
    pos: usize,
    draft_k: usize,
    draft_topk: i32,
    use_ngram: bool,
    use_shadow: bool,
    eos_id: i32,
    turn_end_id: i32,
    max_ctx: usize,
    stats: &mut SpecStats,
) -> Result<(Vec<i32>, i32, usize)> {
    let avail = max_ctx.saturating_sub(pos + 2);
    let k_max = draft_k.min(avail).min(7); // B = k_max + 1 <= 8

    let mut verify_in = Vec::with_capacity(k_max + 1);
    verify_in.push(cur_tok);

    let t_draft = Instant::now();
    let mut drafted = Vec::new();

    if k_max > 0 {
        if use_ngram {
            let ng = ngram_propose(history, k_max);
            if ng.len() >= 2 {
                drafted = ng;
                stats.ngram_cycles += 1;
            }
        }
        if drafted.is_empty() && use_shadow {
            // Sync tiny 15 KB slot table every 4 cycles (keeps GPU shadow table fresh with async promos!)
            if stats.cycles % 4 == 0 {
                eng.sync_slot_table_to_gpu();
            }
            stats.shadow_cycles += 1;
            let mut d_tok = cur_tok;
            let mut d_pos = pos;
            for _ in 0..k_max {
                let next_d = eng.forward_shadow_draft(d_tok, d_pos, draft_topk);
                drafted.push(next_d);
                d_tok = next_d;
                d_pos += 1;
                if next_d == eos_id || next_d == turn_end_id {
                    break;
                }
            }
        }
    }
    stats.draft_sec += t_draft.elapsed().as_secs_f64();

    verify_in.extend_from_slice(&drafted);
    let n_drafted = drafted.len();
    stats.total_drafted += n_drafted as u64;

    // ONE exact full-8-expert batched verification pass (overwrites draft KV slots with exact K/V!)
    let t_ver = Instant::now();
    let verified_next = eng.forward_verify_batch(&verify_in, pos)?;
    stats.verify_sec += t_ver.elapsed().as_secs_f64();

    // Check greedy matches: verified_next[i] is the exact model prediction AFTER verify_in[i]
    let mut emitted = Vec::with_capacity(n_drafted + 1);
    let mut accepted_drafts = 0usize;
    let mut next_cur_tok = verified_next[0];

    for i in 0..n_drafted {
        let exact_tok = verified_next[i];
        if exact_tok == drafted[i] {
            emitted.push(exact_tok);
            history.push(exact_tok);
            accepted_drafts += 1;
            next_cur_tok = verified_next[i + 1];
            if exact_tok == eos_id || exact_tok == turn_end_id {
                break;
            }
        } else {
            // Mismatch at draft[i]: emit exact target token and stop this cycle!
            emitted.push(exact_tok);
            history.push(exact_tok);
            next_cur_tok = exact_tok;
            // Exact token `exact_tok` was NOT yet fed to KV; it becomes the next `cur_tok` at `pos + accepted_drafts + 1`!
            stats.cycles += 1;
            stats.total_accepted += (accepted_drafts + 1) as u64;
            return Ok((emitted, next_cur_tok, pos + accepted_drafts + 1));
        }
    }

    // All drafted tokens matched! Also emit the bonus token `verified_next[n_drafted]`!
    emitted.push(next_cur_tok);
    history.push(next_cur_tok);
    stats.cycles += 1;
    stats.total_accepted += (accepted_drafts + 1) as u64;
    Ok((emitted, next_cur_tok, pos + accepted_drafts + 1))
}
