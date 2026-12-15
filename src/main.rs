mod cache;
mod code_agent;
mod code_env;
mod code_tools;
mod code_wiki;
mod dflash2;
mod engine;
mod engram;
mod ffi;
mod gguf;
mod mtp;
mod pc_agent;
mod pld;
mod rag;
mod rp;
mod server;
mod sherlock;
mod tokenizer;
mod web_tools;
mod wiki;
mod world;

use anyhow::Result;
use engine::{sample_argmax, Qwen4Engine};
use ffi::{fg_bench_cpu, fg_bench_gpu, fg_cpu_pool_shutdown, CpuBenchResult, GpuBenchResult};
use gguf::GgufFile;
use mtp::MtpHead;
use std::io::{self, Write};
use std::time::Instant;
use tokenizer::QwenTokenizer;

const DEFAULT_MODEL: &str = r"C:\Users\FoundersPC\.lmstudio\models\OpenUncensored\Qwen4-35B-A3B-Uncensored\Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf";

#[repr(C)]
#[derive(Default)]
struct IoCounters {
    read_op_count: u64,
    write_op_count: u64,
    other_op_count: u64,
    read_transfer_count: u64,
    write_transfer_count: u64,
    other_transfer_count: u64,
}

extern "system" {
    fn GetCurrentProcess() -> *mut std::ffi::c_void;
    fn GetProcessIoCounters(h_process: *mut std::ffi::c_void, io_counters: *mut IoCounters) -> i32;
}

fn get_process_write_bytes() -> u64 {
    let mut io = IoCounters::default();
    unsafe {
        GetProcessIoCounters(GetCurrentProcess(), &mut io);
    }
    io.write_transfer_count
}

fn cmd_bench_hw() {
    println!("=== FastQwen Bare-Metal Hardware Telemetry ===");
    let mut gpu = GpuBenchResult::default();
    assert_eq!(unsafe { fg_bench_gpu(&mut gpu) }, 0);
    let mut cpu = CpuBenchResult::default();
    assert_eq!(unsafe { fg_bench_cpu(&mut cpu) }, 0);
    println!("RTX 4060 VRAM          : {} MiB free / {} MiB total", gpu.vram_free_mb, gpu.vram_total_mb);
    println!("RTX 4060 GDDR6 Read BW : {:.2} GB/s", gpu.gddr_gbps);
    println!("PCIe H2D / D2H         : {:.2} / {:.2} GB/s", gpu.pcie_h2d_gbps, gpu.pcie_d2h_gbps);
    println!("DDR4-3200 Read (6C pin): {:.2} GB/s", cpu.ddr4_6t_gbps);
    println!("AVX2 Q4 vpmaddubsw BW  : {:.2} GB/s", cpu.avx2_q4_dot_gbps);
    println!("6-Core Spin Barrier    : {:.2} us / dispatch", cpu.barrier_us);
}

fn cmd_run(
    model_path: &str,
    prompt: &str,
    max_tokens: usize,
    ctx: usize,
    raw: bool,
    cache_mb: Option<usize>,
    mode: &str,
    effort: &str,
    temp: f32,
    top_k: i32,
    min_p: f32,
    use_mtp: bool,
    draft_k: usize,
) -> Result<()> {
    let writes_before = get_process_write_bytes();
    let gguf = GgufFile::open(model_path)?;
    let tok = QwenTokenizer::from_gguf(&gguf)?;
    let extra_vram_reserve = if use_mtp { 85 } else { 0 };
    let mut eng = Qwen4Engine::load(&gguf, ctx, 64, cache_mb, extra_vram_reserve)?;
    let mut mtp_head = if use_mtp {
        MtpHead::try_load_adjacent(model_path, ctx, 64)?
    } else {
        None
    };

    let formatted = if raw {
        prompt.to_string()
    } else {
        tok.format_chat_prompt(prompt, effort, None)
    };
    let prompt_ids = tok.encode(&formatted, false);
    println!(
        "Prompt tokens: {} (ctx={}, mode={}, mtp={}, K={}, effort={}, temp={:.2}, top_k={}, min_p={:.2})",
        prompt_ids.len(),
        ctx,
        mode,
        mtp_head.is_some(),
        draft_k,
        effort,
        temp,
        top_k,
        min_p
    );
    println!("--- Output ---");

    let t_pf = Instant::now();
    let mut pos = prompt_ids.len();
    let mut next_tok = if let Some(mtp) = &mut mtp_head {
        mtp.prefill_with_mtp(&mut eng, &prompt_ids)?
    } else {
        let mut p = 0usize;
        let mut nt = 0i32;
        while p < prompt_ids.len() {
            let chunk_end = (p + 8).min(prompt_ids.len());
            let is_last = chunk_end == prompt_ids.len();
            let logits = eng.forward(&prompt_ids[p..chunk_end], p, is_last)?;
            if is_last {
                nt = sample_argmax(logits);
            }
            p = chunk_end;
        }
        nt
    };
    let pf_sec = t_pf.elapsed().as_secs_f64();

    eng.warmup_cache_from_prefill();

    let t_dec = Instant::now();
    let mut gen_count = 0usize;
    let mut utf8_buf: Vec<u8> = Vec::new();
    let mut stdout = io::stdout();

    let emit_tok = |tid: i32, utf8_buf: &mut Vec<u8>, stdout: &mut io::Stdout| -> bool {
        if tid == tok.eos_id || tid == tok.im_end_id || tid == tok.pad_id {
            return true;
        }
        utf8_buf.extend_from_slice(&tok.decode_token_bytes(tid));
        if let Ok(s) = std::str::from_utf8(utf8_buf) {
            print!("{}", s);
            let _ = stdout.flush();
            utf8_buf.clear();
        }
        false
    };

    if let Some(mtp) = &mut mtp_head {
        // Native MTP Speculative Decoding loop!
        'outer: while gen_count < max_tokens {
            if emit_tok(next_tok, &mut utf8_buf, &mut stdout) {
                break;
            }
            gen_count += 1;
            if gen_count >= max_tokens || pos + 1 >= ctx {
                break;
            }
            if pos + draft_k + 1 >= ctx {
                next_tok = eng.forward_doorbell_b1(next_tok, pos, temp, top_k, min_p);
                pos += 1;
                continue;
            }

            let (accepted_drafts, next_anchor) = mtp.speculative_step(&mut eng, next_tok, pos, draft_k, temp, top_k, min_p);
            let n_adv = accepted_drafts.len() + 1;
            pos += n_adv;

            for d_tok in accepted_drafts {
                if emit_tok(d_tok, &mut utf8_buf, &mut stdout) {
                    break 'outer;
                }
                gen_count += 1;
                if gen_count >= max_tokens {
                    break 'outer;
                }
            }
            next_tok = next_anchor;
        }
    } else {
        for _ in 0..max_tokens {
            if emit_tok(next_tok, &mut utf8_buf, &mut stdout) {
                break;
            }
            gen_count += 1;
            if pos + 1 >= ctx {
                break;
            }
            if mode == "doorbell" {
                next_tok = eng.forward_doorbell_b1(next_tok, pos, temp, top_k, min_p);
            } else {
                let logits = eng.forward(&[next_tok], pos, true)?;
                next_tok = sample_argmax(logits);
            }
            pos += 1;
        }
    }
    if !utf8_buf.is_empty() {
        print!("{}", String::from_utf8_lossy(&utf8_buf));
    }
    let dec_sec = t_dec.elapsed().as_secs_f64();
    let writes_after = get_process_write_bytes();

    println!("\n--- Telemetry ---");
    println!(
        "Prefill : {} tok in {:.2}s ({:.2} tok/s)",
        prompt_ids.len(), pf_sec, prompt_ids.len() as f64 / pf_sec.max(1e-6)
    );
    println!(
        "Decode  : {} tok in {:.2}s ({:.2} tok/s)",
        gen_count, dec_sec, gen_count as f64 / dec_sec.max(1e-6)
    );
    if let Some(mtp) = &mtp_head {
        let cyc = mtp.verify_cycles.max(1) as f64;
        println!(
            "MTP Speculative  : {:.1}% accept ({}/{}) | {:.2} tok/cycle | Per-cycle: draft={:.2}ms verify={:.2}ms commit={:.2}ms",
            mtp.acceptance_rate_pct(),
            mtp.total_accepted,
            mtp.total_drafted,
            mtp.avg_tokens_per_cycle(),
            mtp.prof_draft_us / cyc / 1000.0,
            mtp.prof_verify_us / cyc / 1000.0,
            mtp.prof_commit_us / cyc / 1000.0,
        );
    }
    if let Some(cache) = &eng.expert_cache {
        println!(
            "Expert VRAM Cache: {:.1}% hit ({}/{}), {} async promotions",
            cache.hit_rate_pct(), cache.vram_hits, cache.total_lookups, cache.promotions
        );
    }
    if let Some(engram) = &eng.engram {
        println!(
            "Engram SSD Cache : {:.1}% RAM LRU hit ({}/{}), SSD read {:.2} MB",
            engram.hit_rate_pct(), engram.cache_hits, engram.cache_hits + engram.cache_misses,
            engram.ssd_read_bytes as f64 / 1048576.0
        );
    }
    if eng.prof_decode_steps > 0 {
        let s = eng.prof_decode_steps as f64;
        println!(
            "Doorbell Avg Cold: {:.2} exp/L/tok | Per-tok: engram={:.2}ms (ovlp) db={:.2}ms (cpu_wait={:.2}ms cpu_work={:.2}ms) tail={:.2}ms slot={:.2}ms",
            eng.prof_cold_experts as f64 / (s * eng.cfg.n_layer as f64),
            eng.prof_engram_us / s / 1000.0,
            eng.prof_doorbell_us / s / 1000.0,
            eng.prof_cpu_wait_us / s / 1000.0,
            eng.prof_cpu_work_us / s / 1000.0,
            eng.prof_tail_sync_us / s / 1000.0,
            eng.prof_slot_sync_us / s / 1000.0,
        );
    }
    println!("Process Disk Writes: {} bytes (target: 0)", writes_after.saturating_sub(writes_before));
    Ok(())
}

/// Real long-context Needle-in-a-Haystack stress test (verifies QSA Lightning Indexer beyond 2048 tokens!)
fn cmd_bench_needle(
    model_path: &str,
    target_tokens: usize,
    ctx: usize,
    cache_mb: Option<usize>,
    use_mtp: bool,
    draft_k: usize,
) -> Result<()> {
    let gguf = GgufFile::open(model_path)?;
    let tok = QwenTokenizer::from_gguf(&gguf)?;
    let extra_vram_reserve = if use_mtp { 85 } else { 0 };
    let mut eng = Qwen4Engine::load(&gguf, ctx, 64, cache_mb, extra_vram_reserve)?;
    let mut mtp_head = if use_mtp {
        MtpHead::try_load_adjacent(model_path, ctx, 64)?
    } else {
        None
    };

    let filler = "В ходе ежегодного технического аудита серверной инфраструктуры инженеры проверили температурные режимы охлаждения, журналы сетевых коммутаторов и резервные каналы питания в дата-центре без выявления критических отклонений. ";
    let needle = "СЕКРЕТНЫЙ КОД ПРОЕКТА ОРИОН: 9482-КВАНТ-771. Запомни этот точный код! ";
    let mut body = String::new();
    let filler_toks = tok.encode(filler, false).len().max(1);
    let total_chunks = (target_tokens / filler_toks).max(4);
    let needle_at = total_chunks / 2;
    for i in 0..total_chunks {
        if i == needle_at {
            body.push_str(needle);
        }
        body.push_str(filler);
    }
    let user_prompt = format!(
        "Прочитай документ ниже и ответь одним предложением: какой СЕКРЕТНЫЙ КОД ПРОЕКТА ОРИОН указан в тексте?\n\n{}\n\nНазови точный СЕКРЕТНЫЙ КОД ПРОЕКТА ОРИОН.",
        body
    );
    let formatted = tok.format_chat_prompt(&user_prompt, "off", None);
    let prompt_ids = tok.encode(&formatted, false);
    println!(
        "=== Needle-in-a-Haystack Test: {} real tokens (ctx={}, needle at ~50% depth) ===",
        prompt_ids.len(),
        ctx
    );

    let t_pf = Instant::now();
    let (mut next_tok, _) = eng.prefill_cached(&prompt_ids, mtp_head.as_mut())?;
    let pf_s = t_pf.elapsed().as_secs_f64();

    let writes_before_dec = get_process_write_bytes();
    let t_dec = Instant::now();
    let mut pos = prompt_ids.len();
    let mut out_bytes = Vec::new();
    let mut gen_count = 0usize;

    if let Some(mtp) = &mut mtp_head {
        'outer: while gen_count < 128 {
            if next_tok == tok.eos_id || next_tok == tok.im_end_id || next_tok == tok.pad_id {
                break;
            }
            out_bytes.extend_from_slice(&tok.decode_token_bytes(next_tok));
            gen_count += 1;
            if pos + draft_k + 1 >= ctx {
                break;
            }
            let (accepted, next_anchor) = mtp.speculative_step(&mut eng, next_tok, pos, draft_k, 0.0, 1, 0.0);
            pos += accepted.len() + 1;
            for d in accepted {
                if d == tok.eos_id || d == tok.im_end_id || d == tok.pad_id {
                    break 'outer;
                }
                out_bytes.extend_from_slice(&tok.decode_token_bytes(d));
                gen_count += 1;
            }
            next_tok = next_anchor;
        }
    } else {
        for _ in 0..128 {
            if next_tok == tok.eos_id || next_tok == tok.im_end_id || next_tok == tok.pad_id {
                break;
            }
            out_bytes.extend_from_slice(&tok.decode_token_bytes(next_tok));
            gen_count += 1;
            if pos + 1 >= ctx {
                break;
            }
            next_tok = eng.forward_doorbell_b1(next_tok, pos, 0.0, 1, 0.0);
            pos += 1;
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let writes_after_dec = get_process_write_bytes();
    let answer = String::from_utf8_lossy(&out_bytes);
    let passed = answer.contains("9482-КВАНТ-771");

    println!("Answer  : {}", answer.trim());
    println!("Result  : {}", if passed { "PASS (100% exact needle recall!)" } else { "FAIL" });
    println!(
        "Prefill : {} tok in {:.2}s ({:.2} tok/s)",
        prompt_ids.len(), pf_s, prompt_ids.len() as f64 / pf_s.max(1e-6)
    );
    println!(
        "Decode  : {} tok in {:.2}s ({:.2} tok/s) at {} ctx depth",
        gen_count, dec_s, gen_count as f64 / dec_s.max(1e-6), prompt_ids.len()
    );
    println!(
        "Pure Decode Disk Writes (no stdout during decode): {} bytes (target: 0)",
        writes_after_dec.saturating_sub(writes_before_dec)
    );
    Ok(())
}

fn cmd_serve(
    model_path: &str,
    port: u16,
    ctx: usize,
    cache_mb: Option<usize>,
    default_thinking: bool,
    use_mtp: bool,
    draft_k: usize,
) -> Result<()> {
    let gguf = GgufFile::open(model_path)?;
    let tok = QwenTokenizer::from_gguf(&gguf)?;
    let extra_vram_reserve = if use_mtp { 85 } else { 0 };
    let mut eng = Qwen4Engine::load(&gguf, ctx, 64, cache_mb, extra_vram_reserve)?;
    let mut mtp_head = if use_mtp {
        MtpHead::try_load_adjacent(model_path, ctx, 64)?
    } else {
        None
    };
    server::run_http_server(&mut eng, mtp_head.as_mut(), &tok, port, default_thinking, draft_k)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");

    match cmd {
        "bench-hw" => {
            cmd_bench_hw();
        }
        "run" => {
            let mut model = DEFAULT_MODEL.to_string();
            let mut prompt = "Привет! Представься и коротко расскажи о себе.".to_string();
            let mut max_tokens = 256usize;
            let mut ctx = 65536usize;
            let mut raw = false;
            let mut cache_mb: Option<usize> = None;
            let mut mode = "doorbell".to_string();
            let mut effort = "off".to_string();
            let mut temp = 0.0f32;
            let mut top_k = 5i32;
            let mut min_p = 0.35f32;
            let mut use_mtp = true;
            let mut draft_k = 1usize;

            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => { i += 1; model = args[i].clone(); }
                    "--prompt" => { i += 1; prompt = args[i].clone(); }
                    "--max-tokens" | "-n" => { i += 1; max_tokens = args[i].parse()?; }
                    "--ctx" => { i += 1; ctx = args[i].parse()?; }
                    "--cache-mb" => { i += 1; cache_mb = Some(args[i].parse()?); }
                    "--mode" => { i += 1; mode = args[i].clone(); }
                    "--effort" => { i += 1; effort = args[i].clone(); }
                    "--think" => { effort = "high".to_string(); }
                    "--temp" => { i += 1; temp = args[i].parse()?; }
                    "--top-k" => { i += 1; top_k = args[i].parse()?; }
                    "--min-p" => { i += 1; min_p = args[i].parse()?; }
                    "--mtp" => { use_mtp = true; }
                    "--no-mtp" => { use_mtp = false; }
                    "--draft-k" => { i += 1; draft_k = args[i].parse()?; }
                    "--raw" => { raw = true; }
                    _ => {}
                }
                i += 1;
            }
            cmd_run(&model, &prompt, max_tokens, ctx, raw, cache_mb, &mode, &effort, temp, top_k, min_p, use_mtp, draft_k)?;
        }
        "serve" => {
            let mut model = DEFAULT_MODEL.to_string();
            let mut port = 8080u16;
            let mut ctx = 65536usize;
            let mut cache_mb: Option<usize> = None;
            let mut default_thinking = true;
            let mut use_mtp = true;
            let mut draft_k = 1usize;

            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => { i += 1; model = args[i].clone(); }
                    "--port" => { i += 1; port = args[i].parse()?; }
                    "--ctx" => { i += 1; ctx = args[i].parse()?; }
                    "--cache-mb" => { i += 1; cache_mb = Some(args[i].parse()?); }
                    "--think" => { default_thinking = true; }
                    "--no-think" => { default_thinking = false; }
                    "--mtp" => { use_mtp = true; }
                    "--no-mtp" => { use_mtp = false; }
                    "--draft-k" => { i += 1; draft_k = args[i].parse()?; }
                    _ => {}
                }
                i += 1;
            }
            cmd_serve(&model, port, ctx, cache_mb, default_thinking, use_mtp, draft_k)?;
        }
        "bench-needle" => {
            let mut model = DEFAULT_MODEL.to_string();
            let mut target_tokens = 36000usize;
            let mut ctx = 65536usize;
            let mut cache_mb: Option<usize> = None;
            let mut use_mtp = true;
            let mut draft_k = 1usize;

            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => { i += 1; model = args[i].clone(); }
                    "--tokens" => { i += 1; target_tokens = args[i].parse()?; }
                    "--ctx" => { i += 1; ctx = args[i].parse()?; }
                    "--cache-mb" => { i += 1; cache_mb = Some(args[i].parse()?); }
                    "--mtp" => { use_mtp = true; }
                    "--no-mtp" => { use_mtp = false; }
                    "--draft-k" => { i += 1; draft_k = args[i].parse()?; }
                    _ => {}
                }
                i += 1;
            }
            cmd_bench_needle(&model, target_tokens, ctx, cache_mb, use_mtp, draft_k)?;
        }
        "bench-dflash" => {
            let mut model = DEFAULT_MODEL.to_string();
            let mut draft_k = 7usize;
            let mut max_tokens = 128usize;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => { i += 1; model = args[i].clone(); }
                    "--draft-k" => { i += 1; draft_k = args[i].parse()?; }
                    "-n" | "--max-tokens" => { i += 1; max_tokens = args[i].parse()?; }
                    _ => {}
                }
                i += 1;
            }
            let gguf = GgufFile::open(&model)?;
            let tok = QwenTokenizer::from_gguf(&gguf)?;
            let mut eng = Qwen4Engine::load(&gguf, 65536, 16, None, 340)?;
            let mut df = dflash2::DFlash2Drafter::try_load("models/dflash2/qwen4_dflash2.fqdf")?
                .ok_or_else(|| anyhow::anyhow!("Missing models/dflash2/qwen4_dflash2.fqdf"))?;
            let prompt = tok.format_chat_prompt(
                "Write a complete Rust implementation of an LRU cache with O(1) get and put operations and unit tests.",
                "off",
                None,
            );
            let prompt_ids = tok.encode(&prompt, false);
            let mut p = 0usize;
            let mut next_tok = 0i32;
            while p < prompt_ids.len() {
                let end = (p + 16).min(prompt_ids.len());
                let is_last = end == prompt_ids.len();
                let logits = eng.forward(&prompt_ids[p..end], p, is_last)?;
                if is_last {
                    next_tok = sample_argmax(logits);
                }
                df.ingest_target_hidden(&eng, p, end - p, end - p);
                p = end;
            }
            eng.warmup_cache_from_prefill();
            let t0 = Instant::now();
            let mut pos = prompt_ids.len();
            let mut gen = 0usize;
            let mut out_bytes = Vec::new();
            'df_loop: while gen < max_tokens {
                if next_tok == tok.eos_id || next_tok == tok.im_end_id || next_tok == tok.pad_id {
                    break;
                }
                out_bytes.extend_from_slice(&tok.decode_token_bytes(next_tok));
                gen += 1;
                if gen >= max_tokens || pos + draft_k + 2 >= 65536 {
                    break;
                }
                let (acc, next_a) = df.speculative_step(&mut eng, next_tok, pos, draft_k, 0.0, 1, 0.0);
                pos += acc.len() + 1;
                for t in acc {
                    if t == tok.eos_id || t == tok.im_end_id || t == tok.pad_id {
                        break 'df_loop;
                    }
                    out_bytes.extend_from_slice(&tok.decode_token_bytes(t));
                    gen += 1;
                    if gen >= max_tokens {
                        break 'df_loop;
                    }
                }
                next_tok = next_a;
            }
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            println!("--- DFlash2 Output ---\n{}", String::from_utf8_lossy(&out_bytes));
            println!(
                "=== DFlash2 (K={}, B={}): {} tok in {:.2}s ({:.2} tok/s) | AL={:.2} | cycles={} ===",
                draft_k, draft_k + 1, gen, dt, gen as f64 / dt, df.avg_acceptance_len(), df.verify_cycles
            );
        }
        "web-test" => {
            let mut query = String::new();
            let mut fetch_url: Option<String> = None;
            let mut mode = web_tools::WebMode::Fast;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--tor" => { mode = web_tools::WebMode::Tor; }
                    "--fast" => { mode = web_tools::WebMode::Fast; }
                    "--fetch" => { i += 1; if i < args.len() { fetch_url = Some(args[i].clone()); } }
                    arg if !arg.starts_with("--") && query.is_empty() => { query = arg.to_string(); }
                    _ => {}
                }
                i += 1;
            }
            println!(
                "Tor SOCKS5 probe: {:?}",
                web_tools::detect_tor_proxy().unwrap_or_else(|| "not detected (9050/9150)".to_string())
            );
            if !query.is_empty() {
                let hits = web_tools::web_search(&query, 6, mode)?;
                println!("Search mode={} hits={}", mode.as_str(), hits.len());
                for (idx, h) in hits.iter().enumerate() {
                    println!("  {}. [{}] {} -> {}", idx + 1, h.engine, h.title, h.url);
                    if !h.snippet.is_empty() {
                        println!("     {}", h.snippet);
                    }
                }
            }
            if let Some(u) = fetch_url {
                let (title, md) = web_tools::fetch_url_markdown(&u, mode)?;
                println!("Fetch title: {} ({} chars)", title, md.chars().count());
                let preview: String = md.chars().take(600).collect();
                println!("--- Preview ---\n{}", preview);
            }
        }
        _ => {
            println!("FastQwen Engine — Qwen4-35B-A3B (qwen4exp)");
            println!("  fastqwen bench-hw");
            println!("  fastqwen web-test \"<query>\" [--tor|--fast] [--fetch <url>]");
            println!("  fastqwen run --prompt \"...\" [--effort off|low|high|xhigh] [--think] [--ctx 65536] [--mtp|--no-mtp] [--draft-k 1] [--temp 0.85] [--top-k 5] [--min-p 0.35] [-n 256]");
            println!("  fastqwen bench-needle [--tokens 36000] [--ctx 65536] [--mtp|--no-mtp]");
            println!("  fastqwen serve [--port 8080] [--ctx 65536] [--think|--no-think] [--mtp|--no-mtp]");
        }
    }

    unsafe { fg_cpu_pool_shutdown() };
    Ok(())
}
