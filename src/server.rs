use crate::code_agent::{
    align_prefix_tokens_4, build_code_agent_prompt, build_code_system_blocks, CodeMode,
    RoundToolTurn,
};
use crate::code_env::scan_pc_environment;
use crate::code_tools::{execute_code_tool, run_verify_command, ToolExecContext};
use crate::code_wiki::{
    now_unix_ms, CheckpointStore, CodeChatMsg, CodeProjectStore, CodeToolTrace, CodeWikiStore,
    FileDiffEntry,
};
use crate::engine::Qwen4Engine;
use crate::pc_agent::{
    append_pc_log, build_pc_ocr_step_prompt, parse_pc_decision, PcCaptureMeta, PcStepHistory,
};
use crate::ffi::fg_cuda_mem_info;
use crate::mtp::MtpHead;
use crate::rag::{
    apply_chat_cards_upsert, build_chat_dream_prompt, build_memory_system_block,
    build_recap_extraction_prompt, now_unix, parse_recap_json, retrieve_relevant_cards,
    ActivatedCard, ChatMsg, ChatSession, ChatStore, MemoryCard,
};
use crate::rp::{
    build_recent_slop_reminder, build_rp_think_seed, format_director_note_block,
    rp_system_instructions,
};
use crate::sherlock::{
    detect_sherlock_phase, extract_clarifying_questions, prompt_analysis_facts,
    prompt_analysis_falsify, prompt_analysis_final, prompt_analysis_hypotheses,
    prompt_compress_trace, prompt_plan_final, prompt_plan_macro, prompt_plan_redteam,
    prompt_plan_tactics, SherlockPhase,
};
use crate::tokenizer::QwenTokenizer;
use crate::web_tools::{
    builtin_web_tools_json, detect_tor_proxy, execute_builtin_web_tool, extract_qwen4_tool_calls,
    render_qwen4_assistant_tool_calls, render_qwen4_tools_block, tool_call_target_label, WebMode,
};
use crate::wiki::{parse_wiki_updates, WikiStore};
use crate::world::{
    apply_dreaming_json, build_dreaming_prompt, build_micro_dream_prompt, build_world_system_block,
    extract_wikilinks, LoreEntry, SceneHud, WorldStore,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static SEEN_CLIENTS: OnceLock<Mutex<HashMap<(IpAddr, String), Instant>>> = OnceLock::new();

fn log_client_device(stream: &TcpStream, user_agent: &str) {
    let Ok(peer) = stream.peer_addr() else { return; };
    let ip = peer.ip();
    let ua = if user_agent.trim().is_empty() {
        "unknown"
    } else {
        user_agent.trim()
    };
    let key = (ip, ua.to_string());
    let cache = SEEN_CLIENTS.get_or_init(|| Mutex::new(HashMap::new()));
    let should_log = if let Ok(mut map) = cache.lock() {
        match map.get(&key) {
            Some(last) if last.elapsed() < Duration::from_secs(300) => false,
            _ => {
                map.insert(key, Instant::now());
                true
            }
        }
    } else {
        true
    };
    if should_log {
        println!("[CLIENT] {} | {}", ip, ua);
    }
}

// ============================================================================
// Request / Response DTOs
// ============================================================================
fn de_null_string<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(match opt {
        Some(serde_json::Value::String(s)) => s,
        Some(serde_json::Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    })
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default, deserialize_with = "de_null_string")]
    content: String,
    #[serde(default)]
    tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    reasoning_content: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiChatReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    web_mode: Option<String>,
}

fn default_max_tokens() -> usize {
    24576
}

#[derive(Deserialize, Default)]
struct CreateChatReq {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    auto_recap: Option<bool>,
    #[serde(default)]
    recap_threshold_pct: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    web_mode: Option<String>,
    #[serde(default)]
    world_id: Option<String>,
}

#[derive(Deserialize)]
struct PatchChatReq {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    auto_recap: Option<bool>,
    #[serde(default)]
    recap_threshold_pct: Option<u32>,
    #[serde(default)]
    recap_summary: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    web_mode: Option<String>,
    #[serde(default)]
    world_id: Option<String>,
}

#[derive(Deserialize)]
struct CreateCardReq {
    category: String,
    title: String,
    content: String,
    #[serde(default)]
    keywords: Vec<String>,
    #[serde(default)]
    pinned: bool,
}

#[derive(Deserialize)]
struct PatchCardReq {
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    keywords: Option<Vec<String>>,
    #[serde(default)]
    pinned: Option<bool>,
}

#[derive(Deserialize)]
struct SendMessageReq {
    content: String,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    web_mode: Option<String>,
    #[serde(default)]
    director_note: Option<String>,
    #[serde(default)]
    regenerate: bool,
    #[serde(default)]
    images: Vec<String>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
}

#[derive(Deserialize)]
struct RecapReq {
    #[serde(default)]
    keep_recent: Option<usize>,
}

#[derive(Deserialize)]
struct WikiPutReq {
    content: String,
    #[serde(default)]
    reason: Option<String>,
}

#[derive(Deserialize, Default)]
struct WikiIngestReq {
    #[serde(default)]
    chat_id: Option<String>,
    #[serde(default)]
    text: Option<String>,
}

#[derive(Serialize)]
struct DeltaContent {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<serde_json::Value>>,
}

#[derive(Serialize)]
struct StreamChoice {
    index: usize,
    delta: DeltaContent,
    finish_reason: Option<String>,
}

#[derive(Serialize)]
struct StreamChunk {
    id: String,
    object: &'static str,
    model: String,
    choices: Vec<StreamChoice>,
}

// ============================================================================
// Helpers: HTTP responses & Static SPA serving
// ============================================================================
fn send_json(stream: &mut TcpStream, status: &str, body: &str) -> Result<()> {
    let resp = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, PATCH, DELETE, OPTIONS\r\nContent-Length: {}\r\n\r\n{}",
        status,
        body.len(),
        body
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn send_sse_event(stream: &mut TcpStream, event: &str, data: &str) -> bool {
    let payload = format!("event: {}\ndata: {}\n\n", event, data);
    stream.write_all(payload.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn mime_for_path(p: &Path) -> &'static str {
    match p.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        "json" => "application/json",
        "ico" => "image/x-icon",
        _ => "application/octet-stream",
    }
}

fn try_serve_static(stream: &mut TcpStream, web_dist: &Path, req_path: &str) -> Result<bool> {
    if !web_dist.exists() {
        return Ok(false);
    }
    let clean_path = req_path.split('?').next().unwrap_or("/");
    let rel = clean_path.trim_start_matches('/');
    if rel.contains("..") {
        return Ok(false);
    }
    let mut target = if rel.is_empty() {
        web_dist.join("index.html")
    } else {
        web_dist.join(rel)
    };
    if !target.exists() || target.is_dir() {
        target = web_dist.join("index.html");
    }
    if !target.exists() {
        return Ok(false);
    }
    let bytes = fs::read(&target)?;
    let mime = mime_for_path(&target);
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\n\r\n",
        mime,
        bytes.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(&bytes)?;
    stream.flush()?;
    Ok(true)
}

// ============================================================================
// Qwen 4 Official Chat Template + Token Accounting + Recap Execution
// ============================================================================
fn resolve_effort(enable_thinking: Option<bool>, reasoning_effort: Option<&str>, default_thinking: bool) -> &'static str {
    if let Some(eff) = reasoning_effort {
        return match eff {
            "off" => "off",
            "low" => "low",
            "high" => "high",
            "xhigh" => "xhigh",
            "rp" => "rp",
            "sherlock" => "sherlock",
            _ => if default_thinking { "high" } else { "off" },
        };
    }
    if enable_thinking.unwrap_or(default_thinking) {
        "high"
    } else {
        "off"
    }
}

fn build_qwen4_chat_prompt_with_sys_prefix(
    messages: &[ChatMessage],
    effort: &str,
    tools: &[serde_json::Value],
) -> (String, String) {
    let qwen_effort = if effort == "rp" { "high" } else { effort };
    let mut sys_blocks: Vec<String> = vec![format!("Reasoning effort is set to {}.", qwen_effort)];
    if !tools.is_empty() {
        sys_blocks.push(render_qwen4_tools_block(tools));
    }
    let mut start_idx = 0usize;
    while start_idx < messages.len() {
        let r = messages[start_idx].role.as_str();
        if r == "system" || r == "developer" {
            let txt = messages[start_idx].content.trim();
            if !txt.is_empty() {
                sys_blocks.push(txt.to_string());
            }
            start_idx += 1;
        } else {
            break;
        }
    }
    let mut s = format!("<|im_start|>system\n{}<|im_end|>\n", sys_blocks.join("\n\n"));
    let sys_prefix = s.clone();
    for m in &messages[start_idx..] {
        let role = match m.role.as_str() {
            "assistant" | "model" => "assistant",
            "system" | "developer" => "system",
            "tool" => "tool",
            _ => "user",
        };
        if role == "assistant" {
            s.push_str("<|im_start|>assistant\n<think>");
            let rc = m.reasoning_content.as_deref().unwrap_or("").trim();
            if !rc.is_empty() {
                s.push_str(rc);
            }
            s.push_str("</think>");
            s.push_str(m.content.trim());
            if let Some(ref tcs) = m.tool_calls {
                s.push_str(&render_qwen4_assistant_tool_calls(tcs));
            }
            s.push_str("<|im_end|>\n");
        } else if role == "tool" {
            s.push_str("<|im_start|>tool\n");
            s.push_str(&m.content);
            s.push_str("\n<|im_end|>\n");
        } else {
            s.push_str("<|im_start|>");
            s.push_str(role);
            s.push('\n');
            s.push_str(&m.content);
            s.push_str("<|im_end|>\n");
        }
    }
    s.push_str("<|im_start|>assistant\n<think>");
    if effort == "off" {
        s.push_str("</think>");
    } else if effort == "rp" {
        let turn_idx = messages.iter().filter(|m| m.role == "user").count();
        s.push_str(&build_rp_think_seed(turn_idx));
    } else {
        s.push('\n');
    }
    (s, sys_prefix)
}

fn build_qwen4_chat_prompt(
    messages: &[ChatMessage],
    effort: &str,
    tools: &[serde_json::Value],
) -> String {
    build_qwen4_chat_prompt_with_sys_prefix(messages, effort, tools).0
}

fn web_mode_system_hint(web_mode: WebMode) -> Option<String> {
    match web_mode {
        WebMode::Off => None,
        WebMode::Fast => Some(
            "You have live unlimited internet access via `web_search` and `fetch_url`. \
When the user asks for recent information, framework/library APIs, error messages, specs, facts you are not 100% sure about, or mentions a URL, call `web_search` (in English for coding/docs or user language for local queries) and then `fetch_url` on the most relevant link before writing your final answer."
                .to_string(),
        ),
        WebMode::Tor => Some(
            "You have live anonymous Tor web access via `web_search` (DuckDuckGo Onion) and `fetch_url` (including .onion links). \
Call `web_search` and `fetch_url` proactively when looking up online facts, documentation, or URLs, then ground your answer strictly in the fetched results."
                .to_string(),
        ),
    }
}

fn build_session_prompt(
    session: &ChatSession,
    active_cards: &[(MemoryCard, u32)],
    wiki_block: &str,
    effort: &str,
    web_mode: WebMode,
) -> String {
    let mem_block = build_memory_system_block(&session.recap_summary, active_cards);
    let mut sys_parts: Vec<String> = Vec::new();
    // 1. Background tools & reference memory first (supplementary context)
    if let Some(hint) = web_mode_system_hint(web_mode) {
        sys_parts.push(hint);
    }
    if !wiki_block.trim().is_empty() {
        sys_parts.push(wiki_block.trim().to_string());
    }
    if !mem_block.is_empty() {
        sys_parts.push(mem_block);
    }
    // 2. User's System Prompt ALWAYS LAST (highest recency priority, never overridden by cards/wiki!)
    if !session.system_prompt.trim().is_empty() {
        sys_parts.push(format!(
            "[ГЛАВНАЯ СИСТЕМНАЯ ИНСТРУКЦИЯ (ВЫСШИЙ ПРИОРИТЕТ — ИСПОЛЬЗУЙ ВМЕСТЕ С ПАМЯТЬЮ И КОНТЕКСТОМ ЧАТА)]\n{}",
            session.system_prompt.trim()
        ));
    }
    let mut msgs: Vec<ChatMessage> = Vec::new();
    if !sys_parts.is_empty() {
        msgs.push(ChatMessage {
            role: "system".to_string(),
            content: sys_parts.join("\n\n"),
            tool_calls: None,
            reasoning_content: None,
        });
    }
    for m in &session.messages {
        if m.archived {
            continue;
        }
        msgs.push(ChatMessage {
            role: m.role.clone(),
            content: m.content.clone(),
            tool_calls: None,
            reasoning_content: None,
        });
    }
    let tools = if web_mode != WebMode::Off {
        builtin_web_tools_json()
    } else {
        Vec::new()
    };
    build_qwen4_chat_prompt(&msgs, effort, &tools)
}

fn estimate_active_tokens(session: &ChatSession, tok: &QwenTokenizer) -> usize {
    let prompt = build_session_prompt(session, &[], "", "off", WebMode::Off);
    tok.encode(&prompt, false).len()
}

/// Returns `Some(tokens.len() - window)` if the trailing `window` tokens repeat
/// an identical contiguous slice earlier in `tokens[..tokens.len() - window]`.
pub fn detect_verbatim_repeat(tokens: &[i32], window: usize) -> Option<usize> {
    if window == 0 || tokens.len() < window * 2 {
        return None;
    }
    let split = tokens.len() - window;
    let tail = &tokens[split..];
    if tokens[..split].windows(window).any(|w| w == tail) {
        Some(split)
    } else {
        None
    }
}

pub fn validate_image_magic(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        Some("jpg")
    } else if bytes.len() >= 4
        && bytes[0] == 0x89
        && bytes[1] == 0x50
        && bytes[2] == 0x4E
        && bytes[3] == 0x47
    {
        Some("png")
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("webp")
    } else {
        None
    }
}

const HIDDEN_PHOTO_MAGIC: &[u8; 4] = b"FQHD";
const HIDDEN_PHOTO_KEY: &[u8; 16] = b"FqHiddenCam2026!";

fn obfuscate_hidden_photo(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HIDDEN_PHOTO_MAGIC.len() + raw.len());
    out.extend_from_slice(HIDDEN_PHOTO_MAGIC);
    for (i, &b) in raw.iter().enumerate() {
        out.push(b ^ HIDDEN_PHOTO_KEY[i & 15]);
    }
    out
}

fn deobfuscate_hidden_photo(raw: &[u8]) -> Option<Vec<u8>> {
    if raw.len() <= HIDDEN_PHOTO_MAGIC.len() || &raw[..4] != HIDDEN_PHOTO_MAGIC {
        return None;
    }
    let payload = &raw[4..];
    let mut out = Vec::with_capacity(payload.len());
    for (i, &b) in payload.iter().enumerate() {
        out.push(b ^ HIDDEN_PHOTO_KEY[i & 15]);
    }
    Some(out)
}

/// Loads cached `fq_uploads/<img_id>.vis` or encodes `fq_uploads/<img_id>` via `tools/vision_encode.py`
/// using RTX 4060 FP16 Tensor Cores (suspending hot-expert VRAM cache briefly, ~1.5s total).
fn load_or_encode_image_vis(eng: &mut Qwen4Engine, img_id: &str) -> Result<Vec<Vec<f32>>> {
    let img_path = Path::new("fq_uploads").join(img_id);
    if !img_path.exists() {
        anyhow::bail!("image file not found: {}", img_id);
    }
    let vis_path = Path::new("fq_uploads").join(format!("{}.vis", img_id));
    if !vis_path.exists() {
        let Some(mmproj) = eng.mmproj_path.clone() else {
            anyhow::bail!("mmproj-Qwen4-35B-A3B-F16.gguf not found beside model");
        };
        let mut temp_decoded: Option<PathBuf> = None;
        let encode_src = if let Ok(raw_bytes) = fs::read(&img_path) {
            if let Some(decoded) = deobfuscate_hidden_photo(&raw_bytes) {
                let ext = validate_image_magic(&decoded).unwrap_or("jpg");
                let tmp = std::env::temp_dir().join(format!("fq_vis_{}.{}", img_id, ext));
                fs::write(&tmp, &decoded)?;
                temp_decoded = Some(tmp.clone());
                tmp
            } else {
                img_path.clone()
            }
        } else {
            img_path.clone()
        };
        eng.suspend_expert_cache_vram()?;
        let out = std::process::Command::new("python")
            .args([
                "tools/vision_encode.py",
                &mmproj,
                &encode_src.to_string_lossy(),
                &vis_path.to_string_lossy(),
            ])
            .output();
        let _ = eng.resume_expert_cache_vram();
        if let Some(tmp) = temp_decoded {
            let _ = fs::remove_file(tmp);
        }
        let out = out?;
        if !out.status.success() {
            let err_txt = String::from_utf8_lossy(&out.stderr);
            anyhow::bail!("vision_encode.py failed: {}", err_txt.trim());
        }
        println!(
            "[VISION] encoded {} -> {}",
            img_id,
            String::from_utf8_lossy(&out.stdout).trim()
        );
    }

    let raw = fs::read(&vis_path)?;
    if raw.len() < 8 {
        anyhow::bail!("corrupt .vis cache for {}", img_id);
    }
    let n_vis = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    let dim = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    if dim != eng.cfg.n_embd || raw.len() < 8 + n_vis * dim * 4 {
        anyhow::bail!("vision embedding dim mismatch ({} vs {})", dim, eng.cfg.n_embd);
    }
    let mut vecs = Vec::with_capacity(n_vis);
    let mut off = 8usize;
    for _ in 0..n_vis {
        let mut v = Vec::with_capacity(dim);
        for _ in 0..dim {
            v.push(f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]));
            off += 4;
        }
        vecs.push(v);
    }
    Ok(vecs)
}

/// Generates a JSON object with `{` already prefilled at the end of `prompt_str`,
/// tracking JSON string literals & escapes so `{}` inside code strings never trip early stop.
fn run_json_generation_brace_balanced(
    eng: &mut Qwen4Engine,
    tok: &QwenTokenizer,
    prompt_str: &str,
    gen_cap: usize,
) -> Result<String> {
    let prompt_ids = tok.encode(prompt_str, false);
    let max_ctx = eng.cfg.max_ctx;
    let trimmed_ids = if prompt_ids.len() + gen_cap + 64 > max_ctx {
        &prompt_ids[prompt_ids.len().saturating_sub(max_ctx.saturating_sub(gen_cap + 64))..]
    } else {
        &prompt_ids[..]
    };

    eng.invalidate_prefix_cache();
    let (mut next_tok, _) = eng.prefill_cached(trimmed_ids, None)?;
    let mut pos = trimmed_ids.len();
    let mut raw_bytes: Vec<u8> = vec![b'{'];
    let mut brace_depth: i32 = 1;
    let mut in_str = false;
    let mut esc = false;

    for _ in 0..gen_cap {
        if next_tok == tok.eos_id || next_tok == tok.im_end_id || next_tok == tok.pad_id {
            break;
        }
        let piece = tok.decode_token_bytes(next_tok);
        for &b in &piece {
            if in_str {
                if esc {
                    esc = false;
                } else if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else if b == b'"' {
                in_str = true;
            } else if b == b'{' {
                brace_depth += 1;
            } else if b == b'}' {
                brace_depth -= 1;
            }
        }
        raw_bytes.extend_from_slice(&piece);
        if brace_depth <= 0 || pos + 1 >= max_ctx {
            break;
        }
        next_tok = eng.forward_doorbell_b1(next_tok, pos, 0.2, 5, 0.35);
        pos += 1;
    }
    eng.invalidate_prefix_cache();
    Ok(String::from_utf8_lossy(&raw_bytes).into_owned())
}

/// Runs Qwen 4 to compact the oldest unarchived messages of `session` into `recap_summary` + per-chat cards!
fn run_session_recap(
    session: &mut ChatSession,
    eng: &mut Qwen4Engine,
    tok: &QwenTokenizer,
    keep_recent: usize,
) -> Result<(usize, Vec<MemoryCard>, f64)> {
    let t0 = Instant::now();
    let unarchived_indices: Vec<usize> = session
        .messages
        .iter()
        .enumerate()
        .filter(|(_, m)| !m.archived)
        .map(|(i, _)| i)
        .collect();

    if unarchived_indices.len() <= keep_recent.max(1) {
        return Ok((0, Vec::new(), 0.0));
    }

    let archive_count = unarchived_indices.len() - keep_recent;
    let to_archive_idx = &unarchived_indices[..archive_count];
    let to_archive_refs: Vec<&ChatMsg> = to_archive_idx.iter().map(|&i| &session.messages[i]).collect();

    let extract_prompt = build_recap_extraction_prompt(
        &session.system_prompt,
        &session.recap_summary,
        &session.cards,
        &to_archive_refs,
    );
    let raw_str = run_json_generation_brace_balanced(eng, tok, &extract_prompt, 2048)?;
    let (new_recap, new_cards) = parse_recap_json(&raw_str, &session.recap_summary);

    for &idx in to_archive_idx {
        session.messages[idx].archived = true;
    }
    let added = apply_chat_cards_upsert(session, new_recap, new_cards);
    session.recap_count += 1;
    session.updated_at = now_unix();
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "[RECAP] chat={} archived {} msgs -> {} cards updated/added in {:.2}s",
        session.id, archive_count, added.len(), elapsed
    );
    Ok((archive_count, added, elapsed))
}

fn think_budget_for_effort(effort: &str, max_gen: usize) -> Option<usize> {
    let base = match effort {
        "off" => return None,
        "low" => 2048usize,
        "rp" => 4096usize,
        "high" => 6144usize,
        "xhigh" => 16384usize,
        _ => 6144usize,
    };
    // Always reserve headroom for the final answer so thinking can NEVER exhaust max_gen with empty output!
    let answer_reserve = (max_gen / 3).clamp(256, 4096);
    let cap = max_gen.saturating_sub(answer_reserve).max(256);
    Some(base.min(cap))
}

/// Unified token stream runner (supports Native MTP K=1 speculative decoding AND B=1 Doorbell!)
/// Invokes `on_token(tid, gen_idx_1based, cur_pos)` for every emitted token; returns `(gen_count, final_pos)`!
/// When `think_budget` is reached while still inside `<think>`, forces `</think>` at the next token slot
/// so the model gracefully finishes its reasoning and always emits a complete final answer.
fn run_generation_loop<F>(
    eng: &mut Qwen4Engine,
    mut mtp_head: Option<&mut MtpHead>,
    tok: &QwenTokenizer,
    mut next_tok: i32,
    mut pos: usize,
    max_gen: usize,
    max_ctx: usize,
    temp: f32,
    top_k: i32,
    min_p: f32,
    draft_k: usize,
    think_budget: Option<usize>,
    mut on_token: F,
) -> (usize, usize)
where
    F: FnMut(i32, usize, usize) -> bool,
{
    let mut gen_count = 0usize;
    let is_stop = |tid: i32| tid == tok.eos_id || tid == tok.im_end_id || tid == tok.pad_id;
    let mut thinking_active = think_budget.is_some();
    let mut think_toks = 0usize;
    let mut forced_close_done = false;

    let update_think = |tid: i32, active: &mut bool, count: &mut usize| {
        if tid == tok.think_start_id {
            *active = true;
        } else if tid == tok.think_end_id {
            *active = false;
        } else if *active {
            *count += 1;
        }
    };

    if let Some(mtp) = mtp_head.as_deref_mut() {
        'outer: while gen_count < max_gen {
            if is_stop(next_tok) {
                break;
            }
            if !forced_close_done && thinking_active {
                if let Some(budget) = think_budget {
                    if think_toks >= budget && next_tok != tok.think_end_id && pos + 2 < max_ctx {
                        next_tok = tok.think_end_id;
                        forced_close_done = true;
                    }
                }
            }
            update_think(next_tok, &mut thinking_active, &mut think_toks);
            gen_count += 1;
            if !on_token(next_tok, gen_count, pos) {
                break;
            }
            if gen_count >= max_gen || pos + 1 >= max_ctx {
                break;
            }
            if pos + draft_k + 1 >= max_ctx {
                next_tok = eng.forward_doorbell_b1(next_tok, pos, temp, top_k, min_p);
                pos += 1;
                continue;
            }
            let (accepted_drafts, next_anchor) = mtp.speculative_step(eng, next_tok, pos, draft_k, temp, top_k, min_p);
            let mut cur_p = pos + 1;
            pos += accepted_drafts.len() + 1;

            for d_tok in accepted_drafts {
                if is_stop(d_tok) {
                    break 'outer;
                }
                update_think(d_tok, &mut thinking_active, &mut think_toks);
                gen_count += 1;
                if !on_token(d_tok, gen_count, cur_p) {
                    break 'outer;
                }
                cur_p += 1;
                if gen_count >= max_gen {
                    break 'outer;
                }
            }
            next_tok = next_anchor;
        }
    } else {
        for _ in 0..max_gen {
            if is_stop(next_tok) {
                break;
            }
            if !forced_close_done && thinking_active {
                if let Some(budget) = think_budget {
                    if think_toks >= budget && next_tok != tok.think_end_id && pos + 2 < max_ctx {
                        next_tok = tok.think_end_id;
                        forced_close_done = true;
                    }
                }
            }
            update_think(next_tok, &mut thinking_active, &mut think_toks);
            gen_count += 1;
            if !on_token(next_tok, gen_count, pos) {
                break;
            }
            if gen_count >= max_gen || pos + 1 >= max_ctx {
                break;
            }
            next_tok = eng.forward_doorbell_b1(next_tok, pos, temp, top_k, min_p);
            pos += 1;
        }
    }
    (gen_count, pos)
}

// ============================================================================
// HTTP Request Router
// ============================================================================
fn run_wiki_ingest(
    wiki: &WikiStore,
    source_text: &str,
    eng: &mut Qwen4Engine,
    mtp_head: Option<&mut MtpHead>,
    tok: &QwenTokenizer,
    draft_k: usize,
) -> Result<(Vec<String>, f64)> {
    let t0 = Instant::now();
    let index_md = wiki.read_index();
    let relevant = wiki.retrieve_relevant_pages(source_text, 3);
    let mut existing_ctx = String::new();
    for (p, _) in &relevant {
        existing_ctx.push_str(&format!("\n### Existing Page: [[{}]]\n{}\n", p.slug, p.content));
    }

    let sys_prompt = "You are Andrej Karpathy's LLM Wiki Compiler. Your job is to synthesize new information into a clean, compounding personal Markdown wiki.\n\
Rules:\n\
- Update existing pages when the new source adds facts, decisions, or resolves/corrects contradictions.\n\
- Create a new page only for a distinct new topic/project/entity.\n\
- Use [[other-slug]] cross-links where helpful. Keep pages concise, structured, and factual in the language of the source.\n\
- Output ONLY one or more blocks in this exact format (no extra prose; optional folder/slug like personal/punch-cat or projects/fastqwen is encouraged):\n\
<<<WIKI_PAGE: folder/topic-slug\n\
# Page Title\n\
Markdown content...\n\
>>>END_PAGE";

    let user_prompt = format!(
        "## Current Wiki Index\n{}\n{}\n## New Source To Compile\n{}",
        index_md,
        if existing_ctx.is_empty() { "" } else { &existing_ctx },
        source_text.chars().take(12000).collect::<String>()
    );

    let msgs = vec![
        ChatMessage { role: "system".to_string(), content: sys_prompt.to_string(), tool_calls: None, reasoning_content: None },
        ChatMessage { role: "user".to_string(), content: user_prompt, tool_calls: None, reasoning_content: None },
    ];
    let prompt_str = build_qwen4_chat_prompt(&msgs, "off", &[]);
    let prompt_ids = tok.encode(&prompt_str, false);
    let max_ctx = eng.cfg.max_ctx;
    let prompt_len = prompt_ids.len().min(max_ctx.saturating_sub(256));
    let prompt_slice = &prompt_ids[prompt_ids.len().saturating_sub(prompt_len)..];

    let mut mtp_opt = mtp_head;
    let (next_tok, _) = eng.prefill_cached(prompt_slice, mtp_opt.as_deref_mut())?;
    let max_gen = 4096usize.min(max_ctx.saturating_sub(prompt_slice.len() + 2));

    let mut utf8_buf = Vec::new();
    let mut out_text = String::new();
    let mut in_thought = false;

    run_generation_loop(
        eng,
        mtp_opt,
        tok,
        next_tok,
        prompt_slice.len(),
        max_gen,
        max_ctx,
        0.2,
        5,
        0.35,
        draft_k,
        None,
        |tid, _, _| {
            if tid == tok.think_start_id {
                in_thought = true;
                return true;
            }
            if tid == tok.think_end_id {
                in_thought = false;
                utf8_buf.clear();
                return true;
            }
            if in_thought {
                return true;
            }
            utf8_buf.extend_from_slice(&tok.decode_token_bytes(tid));
            if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                out_text.push_str(s);
                utf8_buf.clear();
            }
            true
        },
    );

    let updates = parse_wiki_updates(&out_text);
    let mut updated_slugs = Vec::new();
    for (slug, content) in updates {
        if !content.is_empty() {
            wiki.write_page(&slug, &content, "LLM Wiki ingest")?;
            updated_slugs.push(slug);
        }
    }
    // Zero-loss fallback: if the model omitted <<<WIKI_PAGE tags, save directly so user's note is NEVER lost!
    if updated_slugs.is_empty() {
        let fallback_body = if !out_text.trim().is_empty() {
            out_text.trim().to_string()
        } else {
            source_text.trim().to_string()
        };
        let target_folder = source_text
            .lines()
            .next()
            .and_then(|l| l.strip_prefix("[Target folder:"))
            .and_then(|l| l.strip_suffix(']'))
            .map(|s| s.trim())
            .unwrap_or("");
        let first_title = fallback_body
            .lines()
            .find(|l| !l.trim().is_empty() && !l.trim().starts_with("[Target folder:"))
            .unwrap_or("note")
            .trim_start_matches('#')
            .trim()
            .chars()
            .take(36)
            .collect::<String>();
        let raw_slug = if target_folder.is_empty() {
            first_title
        } else {
            format!("{}/{}", target_folder, first_title)
        };
        let saved = wiki.write_page(&raw_slug, &fallback_body, "LLM Wiki ingest (fallback)")?;
        updated_slugs.push(saved.slug);
    }
    Ok((updated_slugs, t0.elapsed().as_secs_f64()))
}

fn run_sherlock_stage(
    stream: &mut TcpStream,
    eng: &mut Qwen4Engine,
    mut mtp_head: Option<&mut MtpHead>,
    tok: &QwenTokenizer,
    draft_k: usize,
    sys_prompt: &str,
    user_prompt: &str,
    temp: f32,
    top_k: i32,
    min_p: f32,
    max_gen_cap: usize,
    stream_as_content: bool,
    gen_total: &mut usize,
    decode_secs: &mut f64,
    aborted: &mut bool,
) -> Result<String> {
    let msgs = vec![
        ChatMessage { role: "system".to_string(), content: sys_prompt.to_string(), tool_calls: None, reasoning_content: None },
        ChatMessage { role: "user".to_string(), content: user_prompt.to_string(), tool_calls: None, reasoning_content: None },
    ];
    let prompt_str = build_qwen4_chat_prompt(&msgs, "off", &[]);
    let prompt_ids = tok.encode(&prompt_str, false);
    let max_ctx = eng.cfg.max_ctx;
    let prompt_len = prompt_ids.len().min(max_ctx.saturating_sub(128));
    let prompt_slice = &prompt_ids[prompt_ids.len().saturating_sub(prompt_len)..];
    let max_gen = max_gen_cap.min(max_ctx.saturating_sub(prompt_slice.len() + 2));
    if max_gen < 16 {
        return Ok(String::new());
    }
    let (next_tok, _) = eng.prefill_cached(prompt_slice, mtp_head.as_deref_mut())?;
    let mut utf8_buf = Vec::new();
    let mut out = String::new();
    let t_dec = Instant::now();
    let (r_gen, _) = run_generation_loop(
        eng,
        mtp_head,
        tok,
        next_tok,
        prompt_slice.len(),
        max_gen,
        max_ctx,
        temp,
        top_k,
        min_p,
        draft_k,
        None,
        |tid, cur_gen, cur_pos| {
            if tid == tok.think_start_id || tid == tok.think_end_id {
                return true;
            }
            utf8_buf.extend_from_slice(&tok.decode_token_bytes(tid));
            if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                let piece = s.to_string();
                utf8_buf.clear();
                if !piece.is_empty() {
                    out.push_str(&piece);
                    let total_g = *gen_total + cur_gen;
                    let el = (*decode_secs + t_dec.elapsed().as_secs_f64()).max(1e-4);
                    let data = serde_json::json!({
                        "reasoning": if stream_as_content { None } else { Some(&piece) },
                        "content": if stream_as_content { Some(&piece) } else { None },
                        "tok_s": ((total_g as f64 / el) * 10.0).round() / 10.0,
                        "gen_tokens": total_g,
                        "active_tokens": cur_pos + 1,
                    })
                    .to_string();
                    if !send_sse_event(stream, "delta", &data) {
                        *aborted = true;
                        return false;
                    }
                }
            }
            true
        },
    );
    *decode_secs += t_dec.elapsed().as_secs_f64();
    *gen_total += r_gen;
    Ok(out)
}

fn emit_sherlock_header(stream: &mut TcpStream, trace: &mut String, label: &str) {
    let hdr = format!("\n\n=== {} ===\n", label);
    trace.push_str(&hdr);
    let _ = send_sse_event(
        stream,
        "delta",
        &serde_json::json!({ "reasoning": hdr }).to_string(),
    );
}

fn handle_client(
    mut stream: TcpStream,
    eng: &mut Qwen4Engine,
    mut mtp_head: Option<&mut MtpHead>,
    tok: &QwenTokenizer,
    store: &ChatStore,
    wiki: &WikiStore,
    worlds: &WorldStore,
    code_wiki: &CodeWikiStore,
    code_projects: &CodeProjectStore,
    web_dist: &Path,
    default_thinking: bool,
    draft_k: usize,
) -> Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    reader.read_line(&mut req_line)?;
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let full_path = parts[1];
    let path = full_path.split('?').next().unwrap_or(full_path);

    let mut content_len = 0usize;
    let mut user_agent = String::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        if line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("user-agent") {
                user_agent = v.trim().to_string();
            }
        }
    }
    log_client_device(&stream, &user_agent);

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, PUT, PATCH, DELETE, OPTIONS\r\n\r\n";
        stream.write_all(resp.as_bytes())?;
        return Ok(());
    }

    const MAX_HTTP_BODY: usize = 16 * 1024 * 1024;
    if content_len > MAX_HTTP_BODY {
        return send_json(&mut stream, "413 Payload Too Large", r#"{"error":"payload exceeds 16 MB limit"}"#);
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
    }

    // --- 0. Mobile-Safe Image Uploads (/api/uploads) ---
    if method == "POST" && path == "/api/uploads" {
        if body.is_empty() || body.len() > 8 * 1024 * 1024 {
            return send_json(&mut stream, "400 Bad Request", r#"{"error":"image must be 1 B .. 8 MB"}"#);
        }
        let Some(ext) = validate_image_magic(&body) else {
            return send_json(&mut stream, "400 Bad Request", r#"{"error":"unsupported image format (use JPEG/PNG/WebP)"}"#);
        };
        let uploads_dir = Path::new("fq_uploads");
        fs::create_dir_all(uploads_dir)?;
        let ts = now_unix();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0);
        let hidden = parse_query_param(full_path, "hidden").as_deref() == Some("1");
        let img_id = if hidden {
            format!("h-{}-{:08x}.dat", ts, nanos)
        } else {
            format!("img-{}-{:08x}.{}", ts, nanos, ext)
        };
        if hidden {
            fs::write(uploads_dir.join(&img_id), obfuscate_hidden_photo(&body))?;
        } else {
            fs::write(uploads_dir.join(&img_id), &body)?;
        }
        let payload = serde_json::json!({
            "id": img_id,
            "url": format!("/api/uploads/{}", img_id),
        })
        .to_string();
        return send_json(&mut stream, "200 OK", &payload);
    }

    if method == "GET" {
        if let Some(raw_id) = path.strip_prefix("/api/uploads/") {
            let decoded = urlencoding::decode(raw_id).unwrap_or_else(|_| std::borrow::Cow::Borrowed(raw_id));
            let clean = decoded.trim();
            if clean.is_empty()
                || clean.contains('/')
                || clean.contains('\\')
                || clean.contains("..")
            {
                return send_json(&mut stream, "400 Bad Request", r#"{"error":"invalid image id"}"#);
            }
            let file_path = Path::new("fq_uploads").join(clean);
            if let Ok(bytes) = fs::read(&file_path) {
                let (serve_bytes, mime, cache_ctl) = if let Some(decoded) = deobfuscate_hidden_photo(&bytes) {
                    let m = match validate_image_magic(&decoded) {
                        Some("png") => "image/png",
                        Some("webp") => "image/webp",
                        _ => "image/jpeg",
                    };
                    (decoded, m, "no-store")
                } else {
                    (bytes, mime_for_path(&file_path), "public, max-age=31536000")
                };
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: {}\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
                    mime,
                    serve_bytes.len(),
                    cache_ctl
                );
                stream.write_all(hdr.as_bytes())?;
                stream.write_all(&serve_bytes)?;
                stream.flush()?;
                return Ok(());
            }
            return send_json(&mut stream, "404 Not Found", r#"{"error":"image not found"}"#);
        }
    }

    // --- 1. Hardware & Engine Telemetry ---
    if method == "GET" && path == "/api/telemetry" {
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        unsafe { fg_cuda_mem_info(&mut free_b, &mut total_b) };
        let (vram_slots, hit_pct, promos) = if let Some(ref c) = eng.expert_cache {
            (c.pool_q6.n_slots + c.pool_q4.n_slots, c.hit_rate_pct(), c.promotions)
        } else {
            (0, 0.0, 0)
        };
        let engram_hit_pct = eng.engram.as_ref().map_or(0.0, |e| e.hit_rate_pct());
        let (mtp_enabled, mtp_accept_pct) = match &mtp_head {
            Some(m) => (true, m.acceptance_rate_pct()),
            None => (false, 0.0),
        };
        let payload = serde_json::json!({
            "model": "Qwen 4 35B-A3B (Q4_K_M)",
            "max_ctx": eng.cfg.max_ctx,
            "vram_free_mb": free_b / (1024 * 1024),
            "vram_total_mb": total_b / (1024 * 1024),
            "vram_cache_slots": vram_slots,
            "vram_hit_pct": hit_pct,
            "cache_promotions": promos,
            "kv_cached_tokens": eng.token_history.len(),
            "engram_hit_pct": engram_hit_pct,
            "mtp_enabled": mtp_enabled,
            "mtp_accept_pct": mtp_accept_pct,
            "ssd_inference_writes": 0,
            "default_thinking": default_thinking,
            "default_effort": if default_thinking { "high" } else { "off" },
            "default_temperature": 0.85,
            "default_top_k": 5,
            "default_min_p": 0.35,
            "tor_available": detect_tor_proxy().is_some(),
        })
        .to_string();
        return send_json(&mut stream, "200 OK", &payload);
    }

    if method == "GET" && path == "/api/web/status" {
        let tor_proxy = detect_tor_proxy();
        let searxng_configured = std::env::var("FQ_SEARXNG_URL")
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false);
        let payload = serde_json::json!({
            "tor_available": tor_proxy.is_some(),
            "tor_proxy": tor_proxy,
            "searxng_configured": searxng_configured,
        })
        .to_string();
        return send_json(&mut stream, "200 OK", &payload);
    }

    // --- 1.6. FastQwen Code Agent Endpoints (/api/code/*) ---
    if path.starts_with("/api/code") {
        return handle_code_routes(
            method,
            full_path,
            path,
            &body,
            &mut stream,
            eng,
            mtp_head,
            tok,
            code_wiki,
            code_projects,
            draft_k,
        );
    }

    // --- 1.7. FastQwen PC Computer Use Endpoints (/api/pc/*) ---
    if path.starts_with("/api/pc") {
        return handle_pc_routes(method, path, &body, &mut stream, eng, mtp_head, tok, draft_k);
    }

    // --- 1.5. Karpathy LLM Wiki Endpoints (/api/wiki) ---
    if method == "GET" && path == "/api/wiki" {
        let payload = serde_json::json!({
            "pages": wiki.list_pages(),
            "index": wiki.read_index(),
            "log": wiki.read_log_tail(30),
        })
        .to_string();
        return send_json(&mut stream, "200 OK", &payload);
    }

    if method == "POST" && path == "/api/wiki/ingest" {
        let req: WikiIngestReq = serde_json::from_slice(&body).unwrap_or_default();
        let mut source = req.text.unwrap_or_default();
        if source.trim().is_empty() {
            if let Some(cid) = req.chat_id {
                let sess = store.load(&cid)?;
                let mut lines = Vec::new();
                for m in sess.messages.iter().rev().take(12).rev() {
                    lines.push(format!("{}: {}", m.role.to_uppercase(), m.content));
                }
                source = lines.join("\n\n");
            }
        }
        if source.trim().is_empty() {
            return send_json(&mut stream, "400 Bad Request", r#"{"error":"empty source"}"#);
        }
        let (updated_pages, elapsed_sec) = run_wiki_ingest(wiki, &source, eng, mtp_head.as_deref_mut(), tok, draft_k)?;
        let payload = serde_json::json!({
            "updated_pages": updated_pages,
            "pages": wiki.list_pages(),
            "index": wiki.read_index(),
            "log": wiki.read_log_tail(30),
            "elapsed_sec": (elapsed_sec * 100.0).round() / 100.0,
        })
        .to_string();
        return send_json(&mut stream, "200 OK", &payload);
    }

    if let Some(raw_slug) = path.strip_prefix("/api/wiki/") {
        let decoded = urlencoding::decode(raw_slug).unwrap_or_else(|_| std::borrow::Cow::Borrowed(raw_slug));
        let slug = decoded.trim_matches('/');
        if !slug.is_empty() {
            if method == "GET" {
                match wiki.read_page(slug) {
                    Ok(page) => return send_json(&mut stream, "200 OK", &serde_json::to_string(&page)?),
                    Err(_) => return send_json(&mut stream, "404 Not Found", r#"{"error":"wiki page not found"}"#),
                }
            }
            if method == "PUT" {
                let req: WikiPutReq = serde_json::from_slice(&body)?;
                let reason = req.reason.as_deref().unwrap_or("manual UI edit");
                let page = wiki.write_page(slug, &req.content, reason)?;
                return send_json(&mut stream, "200 OK", &serde_json::to_string(&page)?);
            }
            if method == "DELETE" {
                wiki.delete_page(slug)?;
                return send_json(&mut stream, "200 OK", r#"{"ok":true}"#);
            }
        }
    }

    // --- 1c. Per-Session Isolated RP Worlds & Living Lorebook ---
    if method == "GET" && path == "/api/worlds" {
        let list = worlds.list();
        return send_json(&mut stream, "200 OK", &serde_json::to_string(&list)?);
    }

    if method == "POST" && path == "/api/worlds" {
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
        let name = v["name"].as_str().map(|s| s.to_string());
        let id = v["id"].as_str().map(|s| s.to_string());
        let w = worlds.create(id, name)?;
        return send_json(&mut stream, "200 OK", &serde_json::to_string(&w)?);
    }

    if let Some(rest) = path.strip_prefix("/api/worlds/") {
        let segs: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();
        if !segs.is_empty() {
            let wid_cow = urlencoding::decode(segs[0]).unwrap_or_else(|_| std::borrow::Cow::Borrowed(segs[0]));
            let wid = wid_cow.as_ref();
            if segs.len() == 1 && method == "GET" {
                let w = worlds.load_or_create(wid, wid)?;
                return send_json(&mut stream, "200 OK", &serde_json::to_string(&w)?);
            }
            if segs.len() == 1 && method == "DELETE" {
                worlds.delete(wid)?;
                return send_json(&mut stream, "200 OK", r#"{"ok":true}"#);
            }
            if segs.len() == 2 && segs[1] == "scene" && method == "PUT" {
                let mut w = worlds.load_or_create(wid, wid)?;
                let scene: SceneHud = serde_json::from_slice(&body)?;
                w.scene = scene;
                w.updated_at = now_unix();
                worlds.save(&w)?;
                return send_json(&mut stream, "200 OK", &serde_json::to_string(&w)?);
            }
            if segs.len() == 2 && segs[1] == "entries" && method == "POST" {
                let mut w = worlds.load_or_create(wid, wid)?;
                let v: serde_json::Value = serde_json::from_slice(&body)?;
                let ts = now_unix();
                let truth = v["compiled_truth"].as_str().unwrap_or("").to_string();
                let links = extract_wikilinks(&truth);
                let triggers = v["triggers"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.trim().to_string())).filter(|s| !s.is_empty()).collect())
                    .unwrap_or_default();
                let entry = LoreEntry {
                    id: format!("lore-{}-{}", ts, w.entries.len()),
                    kind: v["kind"].as_str().unwrap_or("LORE").to_uppercase(),
                    name: v["name"].as_str().unwrap_or("Untitled").trim().to_string(),
                    triggers,
                    pinned: v["pinned"].as_bool().unwrap_or(false),
                    compiled_truth: truth,
                    voice_profile: v["voice_profile"].as_str().unwrap_or("").trim().to_string(),
                    timeline: Vec::new(),
                    links,
                    updated_at: ts,
                };
                w.entries.push(entry);
                w.updated_at = ts;
                worlds.save(&w)?;
                return send_json(&mut stream, "200 OK", &serde_json::to_string(&w)?);
            }
            if segs.len() == 3 && segs[1] == "entries" {
                let eid_cow = urlencoding::decode(segs[2]).unwrap_or_else(|_| std::borrow::Cow::Borrowed(segs[2]));
                let eid = eid_cow.as_ref();
                let mut w = worlds.load_or_create(wid, wid)?;
                if method == "DELETE" {
                    w.entries.retain(|e| e.id != eid);
                    w.updated_at = now_unix();
                    worlds.save(&w)?;
                    return send_json(&mut stream, "200 OK", &serde_json::to_string(&w)?);
                }
                if method == "PATCH" {
                    let v: serde_json::Value = serde_json::from_slice(&body)?;
                    if let Some(e) = w.entries.iter_mut().find(|e| e.id == eid) {
                        if let Some(k) = v["kind"].as_str() { e.kind = k.to_uppercase(); }
                        if let Some(n) = v["name"].as_str() { e.name = n.trim().to_string(); }
                        if let Some(p) = v["pinned"].as_bool() { e.pinned = p; }
                        if let Some(arr) = v["triggers"].as_array() {
                            e.triggers = arr.iter().filter_map(|x| x.as_str().map(|s| s.trim().to_string())).filter(|s| !s.is_empty()).collect();
                        }
                        if let Some(ct) = v["compiled_truth"].as_str() {
                            e.compiled_truth = ct.to_string();
                            e.links = extract_wikilinks(ct);
                        }
                        if let Some(vp) = v["voice_profile"].as_str() {
                            e.voice_profile = vp.trim().to_string();
                        }
                        e.updated_at = now_unix();
                    }
                    w.updated_at = now_unix();
                    worlds.save(&w)?;
                    return send_json(&mut stream, "200 OK", &serde_json::to_string(&w)?);
                }
            }
        }
    }

    // --- 2. Chat CRUD & Memory Deck Endpoints ---
    if method == "GET" && path == "/api/chats" {
        let list = store.list();
        return send_json(&mut stream, "200 OK", &serde_json::to_string(&list)?);
    }

    if method == "POST" && path == "/api/chats" {
        let req: CreateChatReq = serde_json::from_slice(&body).unwrap_or_default();
        let mut session = store.create(req.title)?;
        let mut changed = false;
        if let Some(sp) = req.system_prompt {
            session.system_prompt = sp;
            changed = true;
        }
        if let Some(ar) = req.auto_recap {
            session.auto_recap = ar;
            changed = true;
        }
        if let Some(th) = req.recap_threshold_pct {
            session.recap_threshold_pct = th.clamp(25, 95);
            changed = true;
        }
        if let Some(t) = req.temperature { session.temperature = t; changed = true; }
        if let Some(k) = req.top_k { session.top_k = k; changed = true; }
        if let Some(p) = req.min_p { session.min_p = p; changed = true; }
        if let Some(e) = req.reasoning_effort { session.reasoning_effort = e; changed = true; }
        if let Some(w) = req.web_mode { session.web_mode = w; changed = true; }
        if let Some(wid) = req.world_id {
            session.world_id = if wid.trim().is_empty() { None } else { Some(wid.trim().to_string()) };
            changed = true;
        }
        if changed {
            store.save(&session)?;
        }
        let active_tokens = estimate_active_tokens(&session, tok);
        let resp = serde_json::json!({
            "session": session,
            "active_tokens": active_tokens,
            "max_ctx": eng.cfg.max_ctx,
        })
        .to_string();
        return send_json(&mut stream, "200 OK", &resp);
    }

    if let Some(rest) = path.strip_prefix("/api/chats/") {
        let segs: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();
        if segs.is_empty() {
            return send_json(&mut stream, "404 Not Found", r#"{"error":"missing id"}"#);
        }
        let chat_id = segs[0];

        if segs.len() == 1 && method == "GET" {
            match store.load(chat_id) {
                Ok(session) => {
                    let active_tokens = estimate_active_tokens(&session, tok);
                    let resp = serde_json::json!({
                        "session": session,
                        "active_tokens": active_tokens,
                        "max_ctx": eng.cfg.max_ctx,
                    })
                    .to_string();
                    return send_json(&mut stream, "200 OK", &resp);
                }
                Err(_) => return send_json(&mut stream, "404 Not Found", r#"{"error":"not found"}"#),
            }
        }

        if segs.len() == 1 && method == "PATCH" {
            let mut session = store.load(chat_id)?;
            let req: PatchChatReq = serde_json::from_slice(&body)?;
            if let Some(t) = req.title { session.title = t; }
            if let Some(sp) = req.system_prompt {
                if sp != session.system_prompt {
                    eng.invalidate_prefix_cache();
                }
                session.system_prompt = sp;
            }
            if let Some(ar) = req.auto_recap { session.auto_recap = ar; }
            if let Some(th) = req.recap_threshold_pct { session.recap_threshold_pct = th.clamp(25, 95); }
            if let Some(rs) = req.recap_summary { session.recap_summary = rs; }
            if let Some(t) = req.temperature { session.temperature = t; }
            if let Some(k) = req.top_k { session.top_k = k; }
            if let Some(p) = req.min_p { session.min_p = p; }
            if let Some(e) = req.reasoning_effort { session.reasoning_effort = e; }
            if let Some(w) = req.web_mode { session.web_mode = w; }
            if let Some(wid) = req.world_id {
                session.world_id = if wid.trim().is_empty() { None } else { Some(wid.trim().to_string()) };
            }
            session.updated_at = now_unix();
            store.save(&session)?;
            let active_tokens = estimate_active_tokens(&session, tok);
            return send_json(
                &mut stream,
                "200 OK",
                &serde_json::json!({ "session": session, "active_tokens": active_tokens, "max_ctx": eng.cfg.max_ctx }).to_string(),
            );
        }

        if segs.len() == 1 && method == "DELETE" {
            store.delete(chat_id)?;
            return send_json(&mut stream, "200 OK", r#"{"ok":true}"#);
        }

        if segs.len() == 2 && segs[1] == "cards" && method == "POST" {
            let mut session = store.load(chat_id)?;
            let req: CreateCardReq = serde_json::from_slice(&body)?;
            let ts = now_unix();
            let card = MemoryCard {
                id: format!("card-{}-m{}", ts, session.cards.len()),
                category: req.category.to_uppercase(),
                title: req.title,
                content: req.content,
                keywords: req.keywords,
                pinned: req.pinned,
                created_at: ts,
            };
            session.cards.push(card.clone());
            session.updated_at = ts;
            store.save(&session)?;
            return send_json(&mut stream, "200 OK", &serde_json::to_string(&card)?);
        }

        if segs.len() == 3 && segs[1] == "cards" {
            let cid = segs[2];
            let mut session = store.load(chat_id)?;
            if method == "DELETE" {
                session.cards.retain(|c| c.id != cid);
                session.updated_at = now_unix();
                store.save(&session)?;
                return send_json(&mut stream, "200 OK", r#"{"ok":true}"#);
            }
            if method == "PATCH" {
                let req: PatchCardReq = serde_json::from_slice(&body)?;
                if let Some(c) = session.cards.iter_mut().find(|c| c.id == cid) {
                    if let Some(cat) = req.category { c.category = cat.to_uppercase(); }
                    if let Some(t) = req.title { c.title = t; }
                    if let Some(ct) = req.content { c.content = ct; }
                    if let Some(kw) = req.keywords { c.keywords = kw; }
                    if let Some(p) = req.pinned { c.pinned = p; }
                    let cloned = c.clone();
                    session.updated_at = now_unix();
                    store.save(&session)?;
                    return send_json(&mut stream, "200 OK", &serde_json::to_string(&cloned)?);
                }
                return send_json(&mut stream, "404 Not Found", r#"{"error":"card not found"}"#);
            }
        }

        if segs.len() == 3 && segs[1] == "messages" && method == "DELETE" {
            let mid_cow = urlencoding::decode(segs[2]).unwrap_or_else(|_| std::borrow::Cow::Borrowed(segs[2]));
            let mid = mid_cow.as_ref();
            let truncate_after = full_path.contains("truncate=1");
            let mut session = store.load(chat_id)?;
            if truncate_after {
                let Some(idx) = session.messages.iter().position(|m| m.id == mid) else {
                    return send_json(&mut stream, "404 Not Found", r#"{"error":"message not found"}"#);
                };
                session.messages.truncate(idx);
            } else {
                let before = session.messages.len();
                session.messages.retain(|m| m.id != mid);
                if session.messages.len() == before {
                    return send_json(&mut stream, "404 Not Found", r#"{"error":"message not found"}"#);
                }
            }
            eng.invalidate_prefix_cache();
            session.updated_at = now_unix();
            store.save(&session)?;
            let active_tokens = estimate_active_tokens(&session, tok);
            return send_json(
                &mut stream,
                "200 OK",
                &serde_json::json!({
                    "session": session,
                    "active_tokens": active_tokens,
                    "max_ctx": eng.cfg.max_ctx,
                })
                .to_string(),
            );
        }

        if segs.len() == 4 && segs[1] == "messages" && segs[3] == "thought" && method == "DELETE" {
            let mid = segs[2];
            let mut session = store.load(chat_id)?;
            if let Some(m) = session.messages.iter_mut().find(|m| m.id == mid) {
                m.reasoning.clear();
                m.think_ms = 0;
                session.updated_at = now_unix();
                store.save(&session)?;
                let active_tokens = estimate_active_tokens(&session, tok);
                return send_json(
                    &mut stream,
                    "200 OK",
                    &serde_json::json!({
                        "session": session,
                        "active_tokens": active_tokens,
                        "max_ctx": eng.cfg.max_ctx,
                    })
                    .to_string(),
                );
            }
            return send_json(&mut stream, "404 Not Found", r#"{"error":"message not found"}"#);
        }

        if segs.len() == 2 && segs[1] == "clear-thoughts" && method == "POST" {
            let mut session = store.load(chat_id)?;
            let mut cleared = 0usize;
            for m in &mut session.messages {
                if !m.reasoning.is_empty() {
                    m.reasoning.clear();
                    m.think_ms = 0;
                    cleared += 1;
                }
            }
            session.updated_at = now_unix();
            store.save(&session)?;
            let active_tokens = estimate_active_tokens(&session, tok);
            return send_json(
                &mut stream,
                "200 OK",
                &serde_json::json!({
                    "session": session,
                    "cleared_count": cleared,
                    "active_tokens": active_tokens,
                    "max_ctx": eng.cfg.max_ctx,
                })
                .to_string(),
            );
        }

        if segs.len() == 2 && segs[1] == "recap" && method == "POST" {
            let mut session = store.load(chat_id)?;
            let req: RecapReq = serde_json::from_slice(&body).unwrap_or(RecapReq { keep_recent: None });
            let keep = req.keep_recent.unwrap_or(2);
            let (archived, added_cards, elapsed) = run_session_recap(&mut session, eng, tok, keep)?;
            store.save(&session)?;
            let active_tokens = estimate_active_tokens(&session, tok);
            let resp = serde_json::json!({
                "session": session,
                "archived_count": archived,
                "added_cards": added_cards,
                "elapsed_sec": elapsed,
                "active_tokens": active_tokens,
                "max_ctx": eng.cfg.max_ctx,
            })
            .to_string();
            return send_json(&mut stream, "200 OK", &resp);
        }

        if segs.len() == 2 && segs[1] == "chat-dream" && method == "POST" {
            let t0 = Instant::now();
            let mut session = store.load(chat_id)?;
            let recent: Vec<ChatMsg> = session
                .messages
                .iter()
                .rev()
                .take(10)
                .cloned()
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            if recent.is_empty() {
                let active_tokens = estimate_active_tokens(&session, tok);
                let resp = serde_json::json!({
                    "session": session,
                    "cards_updated": 0,
                    "elapsed_sec": 0.0,
                    "active_tokens": active_tokens,
                    "max_ctx": eng.cfg.max_ctx,
                })
                .to_string();
                return send_json(&mut stream, "200 OK", &resp);
            }
            let dream_prompt = build_chat_dream_prompt(
                &session.system_prompt,
                &session.recap_summary,
                &session.cards,
                &recent,
            );
            let raw_str = run_json_generation_brace_balanced(eng, tok, &dream_prompt, 1600)?;
            let (new_recap, parsed_cards) = parse_recap_json(&raw_str, &session.recap_summary);
            let touched = apply_chat_cards_upsert(&mut session, new_recap, parsed_cards);
            session.updated_at = now_unix();
            store.save(&session)?;
            let elapsed = t0.elapsed().as_secs_f64();
            println!(
                "[CHAT-DREAM] chat={} updated {} cards in {:.2}s",
                session.id,
                touched.len(),
                elapsed
            );
            let active_tokens = estimate_active_tokens(&session, tok);
            let resp = serde_json::json!({
                "session": session,
                "cards_updated": touched.len(),
                "elapsed_sec": (elapsed * 100.0).round() / 100.0,
                "active_tokens": active_tokens,
                "max_ctx": eng.cfg.max_ctx,
            })
            .to_string();
            return send_json(&mut stream, "200 OK", &resp);
        }

        if segs.len() == 2 && (segs[1] == "dream" || segs[1] == "micro-dream") && method == "POST" {
            let is_micro = segs[1] == "micro-dream";
            let t0 = Instant::now();
            let mut session = store.load(chat_id)?;
            let wid = match session.world_id.clone() {
                Some(id) if !id.trim().is_empty() => id,
                _ => {
                    let id = format!("world-{}", session.id);
                    session.world_id = Some(id.clone());
                    store.save(&session)?;
                    id
                }
            };
            let mut world = worlds.load_or_create(&wid, &session.title)?;
            let take_n = if is_micro { 2 } else { 12 };
            let recent: Vec<ChatMsg> = session.messages.iter().rev().take(take_n).cloned().collect::<Vec<_>>().into_iter().rev().collect();
            let user_body = if is_micro {
                build_micro_dream_prompt(&world, &session.system_prompt, &recent)
            } else {
                build_dreaming_prompt(&world, &session.system_prompt, &recent)
            };
            let dream_prompt = format!(
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think></think>\n{{",
                user_body
            );
            let gen_cap: usize = if is_micro { 768 } else { 1400 };
            let raw_str = run_json_generation_brace_balanced(eng, tok, &dream_prompt, gen_cap)?;
            let (entries_updated, events_added) = match apply_dreaming_json(&mut world, &raw_str) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("[DREAM] JSON parse error: {} | raw tail: {}", e, &raw_str[raw_str.len().saturating_sub(240)..]);
                    (0, 0)
                }
            };
            worlds.save(&world)?;
            let elapsed = t0.elapsed().as_secs_f64();
            let resp = serde_json::json!({
                "world": world,
                "entries_updated": entries_updated,
                "events_added": events_added,
                "elapsed_sec": (elapsed * 100.0).round() / 100.0,
            })
            .to_string();
            return send_json(&mut stream, "200 OK", &resp);
        }

        // POST /api/chats/:id/send (Main FQ-CHAT SSE Streaming + RAG + Auto-Recap + Native MTP!)
        if segs.len() == 2 && segs[1] == "send" && method == "POST" {
            let mut session = store.load(chat_id)?;
            let req: SendMessageReq = serde_json::from_slice(&body)?;
            let effort = resolve_effort(req.enable_thinking, req.reasoning_effort.as_deref(), default_thinking);
            let thinking = effort != "off";
            let temp = req.temperature.unwrap_or(session.temperature);
            let top_k = req.top_k.unwrap_or(session.top_k);
            let min_p = req.min_p.unwrap_or(session.min_p);
            let web_mode_str = req.web_mode.as_deref().unwrap_or(&session.web_mode).to_string();
            session.temperature = temp;
            session.top_k = top_k;
            session.min_p = min_p;
            session.reasoning_effort = effort.to_string();
            session.web_mode = web_mode_str;

            let ts = now_unix();
            let (effective_content, effective_images) = if req.regenerate {
                match session.messages.last() {
                    Some(last_u) if last_u.role == "user" => {
                        (last_u.content.clone(), last_u.images.clone())
                    }
                    _ => {
                        return send_json(
                            &mut stream,
                            "400 Bad Request",
                            r#"{"error":"regenerate requires the last message to be a user message"}"#,
                        );
                    }
                }
            } else {
                let user_msg = ChatMsg {
                    id: format!("msg-u-{}-{}", ts, session.messages.len()),
                    role: "user".to_string(),
                    content: req.content.clone(),
                    reasoning: String::new(),
                    archived: false,
                    tok_s: 0.0,
                    gen_tokens: 0,
                    think_ms: 0,
                    rag_cards: Vec::new(),
                    images: req.images.clone(),
                    timestamp: ts,
                };
                if session.messages.is_empty() && session.title == "NEW SESSION" {
                    let t: String = if req.content.trim().is_empty() && !req.images.is_empty() {
                        "Фото".to_string()
                    } else {
                        req.content.trim().chars().take(42).collect()
                    };
                    if !t.is_empty() {
                        session.title = t;
                    }
                }
                session.messages.push(user_msg);
                session.updated_at = ts;
                store.save(&session)?;
                (req.content.clone(), req.images.clone())
            };

            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
            stream.write_all(hdr.as_bytes())?;
            stream.flush()?;

            let max_ctx = eng.cfg.max_ctx;

            let mut cur_active_toks = estimate_active_tokens(&session, tok);
            let trigger_toks = (max_ctx * session.recap_threshold_pct as usize) / 100;
            let unarchived_count = session.messages.iter().filter(|m| !m.archived).count();

            if session.auto_recap && cur_active_toks >= trigger_toks && unarchived_count >= 5 {
                let _ = send_sse_event(
                    &mut stream,
                    "recap_start",
                    &serde_json::json!({ "active_tokens": cur_active_toks, "threshold_tokens": trigger_toks }).to_string(),
                );
                let keep_recent = (unarchived_count / 3).max(3).min(6);
                if let Ok((archived, added_cards, elapsed)) = run_session_recap(&mut session, eng, tok, keep_recent) {
                    store.save(&session)?;
                    cur_active_toks = estimate_active_tokens(&session, tok);
                    let _ = send_sse_event(
                        &mut stream,
                        "recap_done",
                        &serde_json::json!({
                            "archived_count": archived,
                            "added_cards": added_cards,
                            "recap_summary": session.recap_summary,
                            "cards": session.cards,
                            "active_tokens": cur_active_toks,
                            "elapsed_sec": elapsed,
                        })
                        .to_string(),
                    );
                }
            }

            let retrieved = retrieve_relevant_cards(&session.cards, &effective_content, 6);
            let activated: Vec<ActivatedCard> = retrieved
                .iter()
                .map(|(c, pct)| ActivatedCard {
                    id: c.id.clone(),
                    title: c.title.clone(),
                    category: c.category.clone(),
                    match_pct: *pct,
                    pinned: c.pinned,
                })
                .collect();

            let _ = send_sse_event(
                &mut stream,
                "rag",
                &serde_json::json!({ "activated_cards": activated, "title": session.title }).to_string(),
            );

            let web_mode = WebMode::parse(req.web_mode.as_deref());
            let is_rp_or_world = effort == "rp";
            if is_rp_or_world && session.world_id.is_none() {
                let wid = format!("world-{}", session.id);
                session.world_id = Some(wid);
                store.save(&session)?;
            }

            // Strict isolation: RP chats NEVER pull global fq_wiki/ (Punch, personal notes);
            // instead they use their own isolated Living Lorebook + Scene HUD + Verbatim Archive!
            let wiki_block = if is_rp_or_world {
                if let Some(ref wid) = session.world_id {
                    if let Ok(world) = worlds.load_or_create(wid, &session.title) {
                        build_world_system_block(&world, &session.messages, &effective_content, 8)
                    } else {
                        String::new()
                    }
                } else {
                    String::new()
                }
            } else {
                wiki.build_wiki_system_block(&effective_content, 3)
            };

            let mut prompt_session = session.clone();
            let mut vis_queue: Vec<Vec<f32>> = Vec::new();
            let has_any_images = prompt_session
                .messages
                .iter()
                .any(|m| !m.archived && m.role == "user" && !m.images.is_empty());
            if has_any_images {
                for m in &mut prompt_session.messages {
                    if m.archived || m.role != "user" || m.images.is_empty() {
                        continue;
                    }
                    let mut vis_prefix = String::new();
                    for img_id in &m.images {
                        match load_or_encode_image_vis(eng, img_id) {
                            Ok(vecs) => {
                                let n = vecs.len();
                                vis_prefix.push_str("<|vision_start|>");
                                for _ in 0..n {
                                    vis_prefix.push_str("<|image_pad|>");
                                }
                                vis_prefix.push_str("<|vision_end|>\n");
                                vis_queue.extend(vecs);
                            }
                            Err(e) => {
                                eprintln!("[VISION] error for {}: {}", img_id, e);
                                vis_prefix.push_str(&format!(
                                    "[Система: не удалось закодировать фото {}: {}]\n",
                                    img_id, e
                                ));
                            }
                        }
                    }
                    if !vis_prefix.is_empty() {
                        m.content = format!("{}{}", vis_prefix, m.content);
                    }
                }
            }
            let _ = &effective_images;
            if effort == "rp" {
                let recent_asst: Vec<&str> = prompt_session
                    .messages
                    .iter()
                    .rev()
                    .filter(|m| m.role == "assistant")
                    .take(2)
                    .map(|m| m.content.as_str())
                    .collect();
                let slop_rem = build_recent_slop_reminder(&recent_asst);
                if !prompt_session.system_prompt.is_empty() {
                    prompt_session.system_prompt.push_str("\n\n");
                }
                prompt_session.system_prompt.push_str(&rp_system_instructions());
                if !slop_rem.is_empty() {
                    prompt_session.system_prompt.push('\n');
                    prompt_session.system_prompt.push_str(&slop_rem);
                }
            }
            if let Some(ref dir_note) = req.director_note {
                let blk = format_director_note_block(dir_note);
                if !blk.is_empty() {
                    if let Some(last_u) = prompt_session.messages.last_mut() {
                        last_u.content.push_str(&blk);
                    }
                }
            }
            // In long/old chats (>= 4 active msgs), reinforce the user's active system prompt right
            // before generation (in-memory only, never saved) so old conversation turns never drown it out.
            let active_msg_count = prompt_session.messages.iter().filter(|m| !m.archived).count();
            if active_msg_count >= 4 && !session.system_prompt.trim().is_empty() {
                let sp_brief: String = session.system_prompt.trim().chars().take(800).collect();
                if let Some(last_u) = prompt_session.messages.last_mut() {
                    last_u.content.push_str(&format!(
                        "\n\n[СИСТЕМНАЯ ИНСТРУКЦИЯ (строго соблюдать, высший приоритет): {}]",
                        sp_brief
                    ));
                }
            }
            let mut cur_prompt_str = build_session_prompt(&prompt_session, &retrieved, &wiki_block, effort, web_mode);

            if effort == "sherlock" {
                let t_sh = Instant::now();
                let mut hist_ctx = String::new();
                if !session.recap_summary.trim().is_empty() {
                    hist_ctx.push_str(&format!("Recap:\n{}\n\n", session.recap_summary.trim()));
                }
                if !wiki_block.trim().is_empty() {
                    hist_ctx.push_str(&format!("{}\n\n", wiki_block.trim()));
                }
                for m in session.messages.iter().rev().skip(1).take(8).rev() {
                    if !m.reasoning.trim().is_empty() && m.role == "assistant" {
                        hist_ctx.push_str(&format!("ASSISTANT_TRACE_RECAP: {}\n", m.reasoning.trim()));
                    }
                    hist_ctx.push_str(&format!("{}: {}\n\n", m.role.to_uppercase(), m.content.trim()));
                }

                let phase = detect_sherlock_phase(&session.messages[..session.messages.len().saturating_sub(1)], &effective_content);
                let mut full_trace = String::new();
                let mut full_content = String::new();
                let mut gen_total = 0usize;
                let mut decode_secs = 0.0f64;
                let mut aborted = false;

                match phase {
                    SherlockPhase::Analysis => {
                        emit_sherlock_header(&mut stream, &mut full_trace, "Sherlock [1/4]: Факты и пробелы");
                        let (s1, u1) = prompt_analysis_facts(&hist_ctx, &effective_content);
                        let facts = run_sherlock_stage(&mut stream, eng, mtp_head.as_deref_mut(), tok, draft_k, &s1, &u1, 0.25, top_k, min_p, 1536, false, &mut gen_total, &mut decode_secs, &mut aborted)?;
                        full_trace.push_str(&facts);

                        if !aborted {
                            if let Some(questions) = extract_clarifying_questions(&facts) {
                                let _ = send_sse_event(&mut stream, "thought_done", &serde_json::json!({ "think_ms": t_sh.elapsed().as_millis() as u64 }).to_string());
                                full_content = questions.clone();
                                let _ = send_sse_event(&mut stream, "delta", &serde_json::json!({ "content": questions }).to_string());
                            } else {
                                emit_sherlock_header(&mut stream, &mut full_trace, "Sherlock [2/4]: Спектр гипотез");
                                let (s2, u2) = prompt_analysis_hypotheses(&facts, &effective_content);
                                let hyps = run_sherlock_stage(&mut stream, eng, mtp_head.as_deref_mut(), tok, draft_k, &s2, &u2, 0.75, top_k, min_p, 2048, false, &mut gen_total, &mut decode_secs, &mut aborted)?;
                                full_trace.push_str(&hyps);

                                if !aborted {
                                    emit_sherlock_header(&mut stream, &mut full_trace, "Sherlock [3/4]: Отстрел противоречий");
                                    let (s3, u3) = prompt_analysis_falsify(&facts, &hyps);
                                    let fals = run_sherlock_stage(&mut stream, eng, mtp_head.as_deref_mut(), tok, draft_k, &s3, &u3, 0.25, top_k, min_p, 2560, false, &mut gen_total, &mut decode_secs, &mut aborted)?;
                                    full_trace.push_str(&fals);

                                    if !aborted {
                                        let _ = send_sse_event(&mut stream, "thought_done", &serde_json::json!({ "think_ms": t_sh.elapsed().as_millis() as u64 }).to_string());
                                        let (s4, u4) = prompt_analysis_final(&facts, &fals, &effective_content);
                                        full_content = run_sherlock_stage(&mut stream, eng, mtp_head.as_deref_mut(), tok, draft_k, &s4, &u4, 0.45, top_k, min_p, 3072, true, &mut gen_total, &mut decode_secs, &mut aborted)?;
                                    }
                                }
                            }
                        }
                    }
                    SherlockPhase::Planning => {
                        emit_sherlock_header(&mut stream, &mut full_trace, "Sherlock План [1/4]: Макро от обратного");
                        let (s1, u1) = prompt_plan_macro(&hist_ctx, &effective_content);
                        let macro_out = run_sherlock_stage(&mut stream, eng, mtp_head.as_deref_mut(), tok, draft_k, &s1, &u1, 0.30, top_k, min_p, 2048, false, &mut gen_total, &mut decode_secs, &mut aborted)?;
                        full_trace.push_str(&macro_out);

                        if !aborted {
                            if let Some(questions) = extract_clarifying_questions(&macro_out) {
                                let _ = send_sse_event(&mut stream, "thought_done", &serde_json::json!({ "think_ms": t_sh.elapsed().as_millis() as u64 }).to_string());
                                full_content = questions.clone();
                                let _ = send_sse_event(&mut stream, "delta", &serde_json::json!({ "content": questions }).to_string());
                            } else {
                            emit_sherlock_header(&mut stream, &mut full_trace, "Sherlock План [2/4]: Тактика и контрходы");
                            let (s2, u2) = prompt_plan_tactics(&macro_out, &effective_content);
                            let tactics_out = run_sherlock_stage(&mut stream, eng, mtp_head.as_deref_mut(), tok, draft_k, &s2, &u2, 0.50, top_k, min_p, 2560, false, &mut gen_total, &mut decode_secs, &mut aborted)?;
                            full_trace.push_str(&tactics_out);

                            if !aborted {
                                emit_sherlock_header(&mut stream, &mut full_trace, "Sherlock План [3/4]: Разрушение и дерево «а что если»");
                                let (s3, u3) = prompt_plan_redteam(&macro_out, &tactics_out);
                                let red_out = run_sherlock_stage(&mut stream, eng, mtp_head.as_deref_mut(), tok, draft_k, &s3, &u3, 0.25, top_k, min_p, 3072, false, &mut gen_total, &mut decode_secs, &mut aborted)?;
                                full_trace.push_str(&red_out);

                                if !aborted {
                                    let _ = send_sse_event(&mut stream, "thought_done", &serde_json::json!({ "think_ms": t_sh.elapsed().as_millis() as u64 }).to_string());
                                    let (s4, u4) = prompt_plan_final(&macro_out, &red_out, &effective_content);
                                    full_content = run_sherlock_stage(&mut stream, eng, mtp_head.as_deref_mut(), tok, draft_k, &s4, &u4, 0.35, top_k, min_p, 4096, true, &mut gen_total, &mut decode_secs, &mut aborted)?;
                                }
                            }
                            }
                        }
                    }
                }

                // Post-answer lossless trace compression (AFTER final answer is already streamed!)
                let saved_reasoning = if !aborted && full_trace.chars().count() > 1400 {
                    let (sc, uc) = prompt_compress_trace(&full_trace);
                    let mut dummy_abort = false;
                    let mut comp_gen = 0usize;
                    let mut comp_sec = 0.0f64;
                    let msgs = vec![
                        ChatMessage { role: "system".to_string(), content: sc, tool_calls: None, reasoning_content: None },
                        ChatMessage { role: "user".to_string(), content: uc, tool_calls: None, reasoning_content: None },
                    ];
                    let p_str = build_qwen4_chat_prompt(&msgs, "off", &[]);
                    let p_ids = tok.encode(&p_str, false);
                    let p_len = p_ids.len().min(max_ctx.saturating_sub(128));
                    let p_slice = &p_ids[p_ids.len().saturating_sub(p_len)..];
                    if let Ok((nt, _)) = eng.prefill_cached(p_slice, mtp_head.as_deref_mut()) {
                        let mut ubuf = Vec::new();
                        let mut comp = String::new();
                        let _ = run_generation_loop(eng, mtp_head.as_deref_mut(), tok, nt, p_slice.len(), 600, max_ctx, 0.2, top_k, min_p, draft_k, None, |tid, _, _| {
                            if tid == tok.think_start_id || tid == tok.think_end_id { return true; }
                            ubuf.extend_from_slice(&tok.decode_token_bytes(tid));
                            if let Ok(s) = std::str::from_utf8(&ubuf) { comp.push_str(s); ubuf.clear(); }
                            true
                        });
                        let _ = (&mut dummy_abort, &mut comp_gen, &mut comp_sec);
                        if !comp.trim().is_empty() { comp } else { full_trace }
                    } else {
                        full_trace
                    }
                } else {
                    full_trace
                };

                let final_tok_s = gen_total as f64 / decode_secs.max(1e-4);
                let hit_pct = eng.expert_cache.as_ref().map_or(0.0, |c| c.hit_rate_pct());
                let asst_msg = ChatMsg {
                    id: format!("msg-a-{}-{}", now_unix(), session.messages.len()),
                    role: "assistant".to_string(),
                    content: full_content,
                    reasoning: saved_reasoning,
                    archived: false,
                    tok_s: (final_tok_s * 10.0).round() / 10.0,
                    gen_tokens: gen_total,
                    think_ms: t_sh.elapsed().as_millis() as u64,
                    rag_cards: activated,
                    images: Vec::new(),
                    timestamp: now_unix(),
                };
                session.messages.push(asst_msg.clone());
                session.updated_at = now_unix();
                store.save(&session)?;
                let final_active_toks = estimate_active_tokens(&session, tok);
                let _ = send_sse_event(
                    &mut stream,
                    "done",
                    &serde_json::json!({
                        "message": asst_msg,
                        "active_tokens": final_active_toks,
                        "max_ctx": max_ctx,
                        "tok_s": (final_tok_s * 10.0).round() / 10.0,
                        "vram_hit_pct": (hit_pct * 10.0).round() / 10.0,
                    })
                    .to_string(),
                );
                return Ok(());
            }

            let mut decode_secs: f64 = 0.0;
            let mut full_content = String::new();
            let mut full_reasoning = if effort == "rp" {
                let turn_idx = prompt_session.messages.iter().filter(|m| !m.archived && m.role == "user").count();
                let seed = build_rp_think_seed(turn_idx).trim_start().to_string();
                let _ = send_sse_event(
                    &mut stream,
                    "delta",
                    &serde_json::json!({ "reasoning": seed }).to_string(),
                );
                seed
            } else {
                String::new()
            };
            let mut think_ms: u64 = 0;
            let mut gen_count_total: usize = 0;
            let mut final_pos_seen: usize = 0;
            let mut first_pf_ms: u64 = 0;
            let mut first_prompt_len: usize = 0;
            let mut first_newly_prefilled: usize = 0;
            let mut aborted = false;

            let hit_pct_snap = eng.expert_cache.as_ref().map_or(0.0, |c| c.hit_rate_pct());

            for round in 0..6 {
                let prompt_ids = tok.encode(&cur_prompt_str, false);
                let limit = max_ctx.saturating_sub(64);
                // Preserve <|im_start|>system ... <|im_end|>\n when trimming long chats so system prompt & wiki are NEVER sliced off!
                let prompt_vec: Vec<i32> = if prompt_ids.len() > limit {
                    let sys_end = cur_prompt_str
                        .find("<|im_end|>\n")
                        .map(|i| tok.encode(&cur_prompt_str[..i + "<|im_end|>\n".len()], false).len())
                        .unwrap_or(0)
                        .min(limit / 2);
                    let tail_budget = limit.saturating_sub(sys_end);
                    let mut v = Vec::with_capacity(limit);
                    v.extend_from_slice(&prompt_ids[..sys_end]);
                    v.extend_from_slice(&prompt_ids[prompt_ids.len().saturating_sub(tail_budget)..]);
                    v
                } else {
                    prompt_ids
                };
                let prompt_slice = &prompt_vec[..];
                let max_gen = req.max_tokens.min(max_ctx.saturating_sub(prompt_slice.len() + 2));
                if max_gen < 16 {
                    break;
                }

                let t_pf = Instant::now();
                eng.vis_overrides.clear();
                if !vis_queue.is_empty() {
                    if let Some(&pad_id) = tok.token_to_id.get("<|image_pad|>") {
                        let mut vi = 0usize;
                        for (pos_idx, &tid) in prompt_slice.iter().enumerate() {
                            if tid == pad_id && vi < vis_queue.len() {
                                eng.vis_overrides.insert(pos_idx, vis_queue[vi].clone());
                                vi += 1;
                            }
                        }
                        if !eng.vis_overrides.is_empty() && round == 0 {
                            eng.invalidate_prefix_cache();
                        }
                    }
                }
                // Align snapshot to a 4-token QSA indexer block boundary (and keep >=4 tail tokens fresh)
                // so Turn N+1 never reads corrupted partial-block keys from idx_k_raw_cache!
                let aligned_save = (prompt_slice.len().saturating_sub(4) / 4) * 4;
                let save_prefix_at = if aligned_save >= 16 {
                    Some(aligned_save)
                } else {
                    None
                };
                let (next_tok, newly_prefilled) = eng.prefill_cached_with_prefix_save(
                    prompt_slice,
                    mtp_head.as_deref_mut(),
                    save_prefix_at,
                )?;
                eng.vis_overrides.clear();
                let pf_ms = (t_pf.elapsed().as_secs_f64() * 1000.0) as u64;
                if round == 0 {
                    first_pf_ms = pf_ms;
                    first_prompt_len = prompt_slice.len();
                    first_newly_prefilled = newly_prefilled;
                    let _ = send_sse_event(
                        &mut stream,
                        "prefill_done",
                        &serde_json::json!({
                            "prompt_tokens": prompt_slice.len(),
                            "newly_prefilled": newly_prefilled,
                            "prefill_ms": pf_ms,
                            "max_ctx": max_ctx,
                        })
                        .to_string(),
                    );
                }

                let mut utf8_buf: Vec<u8> = Vec::new();
                let mut answer_toks: Vec<i32> = Vec::new();
                let mut answer_tok_lens: Vec<usize> = Vec::new();
                let mut round_raw_content = String::new();
                let mut round_clean_content = String::new();
                let mut round_reasoning = String::new();
                let mut in_thought = thinking;
                let mut in_tool_call = false;
                let mut repeat_tripped = false;
                let mut trim_leading_newlines = true;
                let mut think_start: Option<Instant> = if thinking { Some(Instant::now()) } else { None };
                let think_budget = think_budget_for_effort(effort, max_gen);

                let round_temp = if round >= 1 && web_mode != WebMode::Off {
                    temp.min(0.30)
                } else {
                    temp
                };
                let t_round_dec = Instant::now();
                let (round_gen, round_final_pos) = run_generation_loop(
                    eng,
                    mtp_head.as_deref_mut(),
                    tok,
                    next_tok,
                    prompt_slice.len(),
                    max_gen,
                    max_ctx,
                    round_temp,
                    top_k,
                    min_p,
                    draft_k,
                    think_budget,
                    |tid, cur_gen, cur_pos| {
                        final_pos_seen = cur_pos + 1;
                        let total_gen = gen_count_total + cur_gen;
                        if tid == tok.think_start_id {
                            in_thought = true;
                            trim_leading_newlines = true;
                            if think_start.is_none() {
                                think_start = Some(Instant::now());
                            }
                            return true;
                        }
                        if tid == tok.think_end_id {
                            in_thought = false;
                            trim_leading_newlines = true;
                            utf8_buf.clear();
                            if let Some(ts0) = think_start.take() {
                                think_ms += ts0.elapsed().as_millis() as u64;
                            }
                            let _ = send_sse_event(
                                &mut stream,
                                "thought_done",
                                &serde_json::json!({ "think_ms": think_ms }).to_string(),
                            );
                            return true;
                        }
                        if tid == tok.tool_call_start_id {
                            in_thought = false;
                            in_tool_call = true;
                            round_raw_content.push_str("<tool_call>");
                            utf8_buf.clear();
                            return true;
                        }
                        if tid == tok.tool_call_end_id {
                            in_tool_call = false;
                            round_raw_content.push_str("</tool_call>");
                            utf8_buf.clear();
                            return true;
                        }
                        utf8_buf.extend_from_slice(&tok.decode_token_bytes(tid));
                        if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                            let raw_s = s.to_string();
                            utf8_buf.clear();
                            if in_tool_call {
                                round_raw_content.push_str(&raw_s);
                                return true;
                            }
                            if !in_thought && raw_s.contains("<tool_call>") {
                                in_tool_call = true;
                                round_raw_content.push_str(&raw_s);
                                return true;
                            }
                            let emit = if trim_leading_newlines {
                                let trimmed = raw_s.trim_start_matches('\n');
                                if !trimmed.is_empty() {
                                    trim_leading_newlines = false;
                                }
                                trimmed.to_string()
                            } else {
                                raw_s
                            };
                            if !emit.is_empty() {
                                if in_thought {
                                    round_reasoning.push_str(&emit);
                                    full_reasoning.push_str(&emit);
                                } else {
                                    round_raw_content.push_str(&emit);
                                    round_clean_content.push_str(&emit);
                                    full_content.push_str(&emit);
                                    answer_toks.push(tid);
                                    answer_tok_lens.push(emit.len());
                                    if detect_verbatim_repeat(&answer_toks, 36).is_some() {
                                        // Trim the duplicated 36-token suffix from saved content and stop cleanly
                                        let dup_bytes: usize = answer_tok_lens
                                            .iter()
                                            .rev()
                                            .take(36)
                                            .sum();
                                        let keep = full_content.len().saturating_sub(dup_bytes);
                                        if full_content.is_char_boundary(keep) {
                                            full_content.truncate(keep);
                                            full_content = full_content.trim_end().to_string();
                                        }
                                        repeat_tripped = true;
                                        eprintln!("[FQ-CHAT] Verbatim 36-token repeat detected -> stopped & trimmed cleanly");
                                        return false;
                                    }
                                }
                                let elapsed_s = (decode_secs + t_round_dec.elapsed().as_secs_f64()).max(1e-4);
                                let cur_tok_s = total_gen as f64 / elapsed_s;
                                let data = serde_json::json!({
                                    "reasoning": if in_thought { Some(&emit) } else { None },
                                    "content": if in_thought { None } else { Some(&emit) },
                                    "tok_s": (cur_tok_s * 10.0).round() / 10.0,
                                    "gen_tokens": total_gen,
                                    "active_tokens": cur_pos + 1,
                                    "vram_hit_pct": (hit_pct_snap * 10.0).round() / 10.0,
                                })
                                .to_string();
                                if !send_sse_event(&mut stream, "delta", &data) {
                                    aborted = true;
                                    return false;
                                }
                            }
                        }
                        true
                    },
                );
                decode_secs += t_round_dec.elapsed().as_secs_f64();
                gen_count_total += round_gen;
                if final_pos_seen == 0 {
                    final_pos_seen = round_final_pos;
                }
                if let Some(ts0) = think_start.take() {
                    think_ms += ts0.elapsed().as_millis() as u64;
                }
                if aborted || repeat_tripped || web_mode == WebMode::Off || round == 5 {
                    break;
                }

                let (clean_parsed, calls) = extract_qwen4_tool_calls(&round_raw_content);
                if calls.is_empty() {
                    break;
                }

                // Append assistant tool-calling turn to prompt history (reusing KV prefix on next round!)
                if effort != "off" {
                    cur_prompt_str.push_str(round_reasoning.trim());
                    cur_prompt_str.push_str("</think>");
                }
                cur_prompt_str.push_str(&clean_parsed);
                if !clean_parsed.is_empty() {
                    cur_prompt_str.push('\n');
                }
                let tc_vals: Vec<serde_json::Value> = calls
                    .iter()
                    .map(|c| {
                        serde_json::json!({
                            "type": "function",
                            "function": { "name": c.name, "arguments": c.arguments }
                        })
                    })
                    .collect();
                cur_prompt_str.push_str(&render_qwen4_assistant_tool_calls(&tc_vals));
                cur_prompt_str.push_str("<|im_end|>\n");

                for call in &calls {
                    let target = tool_call_target_label(call);
                    let _ = send_sse_event(
                        &mut stream,
                        "tool_call",
                        &serde_json::json!({
                            "id": call.id,
                            "name": call.name,
                            "target": target,
                            "mode": web_mode.as_str(),
                            "round": round + 1,
                        })
                        .to_string(),
                    );
                    let t_tool = Instant::now();
                    let (tool_out, summary) = execute_builtin_web_tool(call, web_mode);
                    let elapsed_ms = t_tool.elapsed().as_millis() as u64;
                    let _ = send_sse_event(
                        &mut stream,
                        "tool_done",
                        &serde_json::json!({
                            "id": call.id,
                            "name": call.name,
                            "target": target,
                            "mode": web_mode.as_str(),
                            "summary": summary,
                            "elapsed_ms": elapsed_ms,
                        })
                        .to_string(),
                    );
                    let trace_line = format!(
                        "\n[Web:{}] {}(\"{}\") → {}\n",
                        web_mode.as_str(),
                        call.name,
                        target,
                        summary
                    );
                    full_reasoning.push_str(&trace_line);
                    let _ = send_sse_event(
                        &mut stream,
                        "delta",
                        &serde_json::json!({ "reasoning": trace_line }).to_string(),
                    );
                    cur_prompt_str.push_str("<|im_start|>tool\n");
                    cur_prompt_str.push_str(&tool_out);
                    cur_prompt_str.push_str("\n<|im_end|>\n");
                }
                cur_prompt_str.push_str("<|im_start|>assistant\n<think>");
                if effort == "off" {
                    cur_prompt_str.push_str("</think>");
                }
                if !full_content.is_empty() && !full_content.ends_with('\n') {
                    full_content.push_str("\n\n");
                }
                let _ = round_clean_content;
            }

            // Save recurrent snapshot when non-thinking so next turn in same chat gets instant prefix cache!
            if !thinking && web_mode == WebMode::Off {
                let _ = eng.save_recurrent_snapshot();
                if let Some(m) = mtp_head.as_deref_mut() {
                    let hc_bytes = eng.cfg.hc_count * eng.cfg.n_embd * 4;
                    let _ = m.save_h_anchor_snapshot(hc_bytes);
                }
            }

            let dec_s = decode_secs.max(1e-4);
            let final_tok_s = gen_count_total as f64 / dec_s;
            let hit_pct = eng.expert_cache.as_ref().map_or(0.0, |c| c.hit_rate_pct());

            let asst_msg = ChatMsg {
                id: format!("msg-a-{}-{}", now_unix(), session.messages.len()),
                role: "assistant".to_string(),
                content: full_content,
                reasoning: full_reasoning,
                archived: false,
                tok_s: (final_tok_s * 10.0).round() / 10.0,
                gen_tokens: gen_count_total,
                think_ms,
                rag_cards: activated,
                images: Vec::new(),
                timestamp: now_unix(),
            };
            session.messages.push(asst_msg.clone());
            session.updated_at = now_unix();
            store.save(&session)?;

            let final_active_toks = estimate_active_tokens(&session, tok);
            let mtp_str = match &mtp_head {
                Some(m) => format!(" | MTP={:.1}%", m.acceptance_rate_pct()),
                None => String::new(),
            };
            println!(
                "[FQ-CHAT] chat={} prefill={} (new={}) {}ms | gen={} tok ({:.1} tok/s) | web={} | ctx={}/{} | hit={:.1}%{}",
                session.id, first_prompt_len, first_newly_prefilled, first_pf_ms, gen_count_total, final_tok_s, web_mode.as_str(), final_active_toks, max_ctx, hit_pct, mtp_str
            );

            let _ = send_sse_event(
                &mut stream,
                "done",
                &serde_json::json!({
                    "message": asst_msg,
                    "active_tokens": final_active_toks,
                    "max_ctx": max_ctx,
                    "tok_s": (final_tok_s * 10.0).round() / 10.0,
                    "vram_hit_pct": (hit_pct * 10.0).round() / 10.0,
                })
                .to_string(),
            );
            return Ok(());
        }
    }

    // --- 3. OpenAI-Compatible API (/v1/models, /v1/chat/completions) ---
    if method == "GET" && path.starts_with("/v1/models") {
        let resp_body = r#"{"object":"list","data":[{"id":"qwen4-35b-a3b-fastqwen","object":"model"}]}"#;
        return send_json(&mut stream, "200 OK", resp_body);
    }

    if method == "POST" && path.starts_with("/v1/chat/completions") {
        let mut req: OpenAiChatReq = serde_json::from_slice(&body)?;
        let model_name = req.model.unwrap_or_else(|| "qwen4-35b-a3b-fastqwen".to_string());
        let effort = resolve_effort(req.enable_thinking, req.reasoning_effort.as_deref(), default_thinking);
        let thinking = effort != "off";
        let temp = req.temperature.unwrap_or(0.6);
        let top_k = req.top_k.unwrap_or(5);
        let min_p = req.min_p.unwrap_or(0.35);

        let has_external_tools = req.tools.as_ref().map_or(false, |t| !t.is_empty());
        let web_mode = if has_external_tools {
            WebMode::Off
        } else {
            WebMode::parse(req.web_mode.as_deref())
        };
        let active_tools = if has_external_tools {
            req.tools.clone().unwrap_or_default()
        } else if web_mode != WebMode::Off {
            if let Some(hint) = web_mode_system_hint(web_mode) {
                req.messages.insert(
                    0,
                    ChatMessage {
                        role: "system".to_string(),
                        content: hint,
                        tool_calls: None,
                        reasoning_content: None,
                    },
                );
            }
            builtin_web_tools_json()
        } else {
            Vec::new()
        };

        let (mut cur_prompt_str, sys_prefix_str) =
            build_qwen4_chat_prompt_with_sys_prefix(&req.messages, effort, &active_tools);
        let sys_prefix_tok_len = tok.encode(&sys_prefix_str, false).len();
        let max_ctx = eng.cfg.max_ctx;

        if req.stream {
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
            stream.write_all(hdr.as_bytes())?;
        }

        let mut decode_secs: f64 = 0.0;
        let mut full_text = String::new();
        let mut full_reasoning = String::new();
        let mut parsed_external_calls = Vec::new();
        let mut gen_count_total: usize = 0;
        let mut first_prompt_len: usize = 0;
        let mut first_newly_prefilled: usize = 0;
        let mut first_pf_s: f64 = 0.0;
        let max_rounds = if web_mode != WebMode::Off { 6 } else { 1 };

        for round in 0..max_rounds {
            let prompt_ids = tok.encode(&cur_prompt_str, false);
            let prompt_len = prompt_ids.len().min(max_ctx.saturating_sub(64));
            let prompt_slice = &prompt_ids[prompt_ids.len().saturating_sub(prompt_len)..];
            let max_gen = req.max_tokens.min(max_ctx.saturating_sub(prompt_slice.len() + 2));
            if max_gen < 16 {
                break;
            }

            let save_prefix_at = if web_mode != WebMode::Off {
                Some(prompt_slice.len())
            } else if sys_prefix_tok_len > 0 && sys_prefix_tok_len < prompt_slice.len() {
                Some(sys_prefix_tok_len)
            } else {
                None
            };

            let t_pf = Instant::now();
            let (next_tok, newly_prefilled) = eng.prefill_cached_with_prefix_save(
                prompt_slice,
                mtp_head.as_deref_mut(),
                save_prefix_at,
            )?;
            let pf_s = t_pf.elapsed().as_secs_f64();
            if round == 0 {
                first_prompt_len = prompt_slice.len();
                first_newly_prefilled = newly_prefilled;
                first_pf_s = pf_s;
            }

            let mut utf8_buf: Vec<u8> = Vec::new();
            let mut round_raw_content = String::new();
            let mut round_reasoning = String::new();
            let mut in_thought = thinking;
            let mut in_tool_call = false;
            let mut trim_leading_newlines = true;
            let mut aborted = false;
            let think_budget = think_budget_for_effort(effort, max_gen);

            let round_temp = if round >= 1 && web_mode != WebMode::Off {
                temp.min(0.30)
            } else {
                temp
            };
            let t_round_dec = Instant::now();
            let (round_gen, _) = run_generation_loop(
                eng,
                mtp_head.as_deref_mut(),
                tok,
                next_tok,
                prompt_slice.len(),
                max_gen,
                max_ctx,
                round_temp,
                top_k,
                min_p,
                draft_k,
                think_budget,
                |tid, cur_gen, _| {
                    let total_gen = gen_count_total + cur_gen;
                    if tid == tok.think_start_id {
                        in_thought = true;
                        trim_leading_newlines = true;
                        return true;
                    }
                    if tid == tok.think_end_id {
                        in_thought = false;
                        trim_leading_newlines = true;
                        utf8_buf.clear();
                        return true;
                    }
                    if tid == tok.tool_call_start_id {
                        in_thought = false;
                        in_tool_call = true;
                        round_raw_content.push_str("<tool_call>");
                        utf8_buf.clear();
                        return true;
                    }
                    if tid == tok.tool_call_end_id {
                        in_tool_call = false;
                        round_raw_content.push_str("</tool_call>");
                        utf8_buf.clear();
                        return true;
                    }
                    utf8_buf.extend_from_slice(&tok.decode_token_bytes(tid));
                    if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                        let raw_s = s.to_string();
                        utf8_buf.clear();
                        if in_tool_call {
                            round_raw_content.push_str(&raw_s);
                            return true;
                        }
                        if !in_thought && raw_s.contains("<tool_call>") {
                            in_tool_call = true;
                            round_raw_content.push_str(&raw_s);
                            return true;
                        }
                        let emit = if trim_leading_newlines {
                            let trimmed = raw_s.trim_start_matches('\n');
                            if !trimmed.is_empty() {
                                trim_leading_newlines = false;
                            }
                            trimmed.to_string()
                        } else {
                            raw_s
                        };
                        if !emit.is_empty() {
                            if in_thought {
                                round_reasoning.push_str(&emit);
                                full_reasoning.push_str(&emit);
                            } else {
                                round_raw_content.push_str(&emit);
                                full_text.push_str(&emit);
                            }
                            if req.stream {
                                let (content, reasoning_content) = if in_thought {
                                    (None, Some(emit))
                                } else {
                                    (Some(emit), None)
                                };
                                let chunk = StreamChunk {
                                    id: "chatcmpl-fastqwen".to_string(),
                                    object: "chat.completion.chunk",
                                    model: model_name.clone(),
                                    choices: vec![StreamChoice {
                                        index: 0,
                                        delta: DeltaContent {
                                            role: if total_gen == 1 { Some("assistant".to_string()) } else { None },
                                            content,
                                            reasoning_content,
                                            tool_calls: None,
                                        },
                                        finish_reason: None,
                                    }],
                                };
                                if let Ok(js) = serde_json::to_string(&chunk) {
                                    let payload = format!("data: {}\n\n", js);
                                    if stream.write_all(payload.as_bytes()).is_err() {
                                        aborted = true;
                                        return false;
                                    }
                                    let _ = stream.flush();
                                }
                            }
                        }
                    }
                    true
                },
            );
            decode_secs += t_round_dec.elapsed().as_secs_f64();
            gen_count_total += round_gen;
            if aborted {
                break;
            }

            let (clean_parsed, calls) = extract_qwen4_tool_calls(&round_raw_content);
            if has_external_tools {
                if !calls.is_empty() {
                    full_text = clean_parsed;
                    parsed_external_calls = calls;
                }
                break;
            }
            if calls.is_empty() || web_mode == WebMode::Off || round + 1 >= max_rounds {
                break;
            }

            if effort != "off" {
                cur_prompt_str.push_str(round_reasoning.trim());
                cur_prompt_str.push_str("</think>");
            }
            cur_prompt_str.push_str(&clean_parsed);
            if !clean_parsed.is_empty() {
                cur_prompt_str.push('\n');
            }
            let tc_vals: Vec<serde_json::Value> = calls
                .iter()
                .map(|c| {
                    serde_json::json!({
                        "type": "function",
                        "function": { "name": c.name, "arguments": c.arguments }
                    })
                })
                .collect();
            cur_prompt_str.push_str(&render_qwen4_assistant_tool_calls(&tc_vals));
            cur_prompt_str.push_str("<|im_end|>\n");

            for call in &calls {
                let target = tool_call_target_label(call);
                let (tool_out, summary) = execute_builtin_web_tool(call, web_mode);
                let trace_line = format!("\n[Web:{}] {}(\"{}\") → {}\n", web_mode.as_str(), call.name, target, summary);
                full_reasoning.push_str(&trace_line);
                if req.stream {
                    let chunk = StreamChunk {
                        id: "chatcmpl-fastqwen".to_string(),
                        object: "chat.completion.chunk",
                        model: model_name.clone(),
                        choices: vec![StreamChoice {
                            index: 0,
                            delta: DeltaContent {
                                role: None,
                                content: None,
                                reasoning_content: Some(trace_line),
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                    };
                    if let Ok(js) = serde_json::to_string(&chunk) {
                        let _ = stream.write_all(format!("data: {}\n\n", js).as_bytes());
                        let _ = stream.flush();
                    }
                }
                cur_prompt_str.push_str("<|im_start|>tool\n");
                cur_prompt_str.push_str(&tool_out);
                cur_prompt_str.push_str("\n<|im_end|>\n");
            }
            cur_prompt_str.push_str("<|im_start|>assistant\n<think>");
            if effort == "off" {
                cur_prompt_str.push_str("</think>");
            }
            if !full_text.is_empty() && !full_text.ends_with('\n') {
                full_text.push_str("\n\n");
            }
        }

        let dec_s = decode_secs;
        let hit = eng.expert_cache.as_ref().map_or(0.0, |c| c.hit_rate_pct());
        println!(
            "[OpenAI] prompt={} tok (new={}, {:.2}s) | gen={} tok ({:.2} tok/s) | effort={} | web={} | tools={} | VRAM hit={:.1}%",
            first_prompt_len,
            first_newly_prefilled,
            first_pf_s,
            gen_count_total,
            gen_count_total as f64 / dec_s.max(1e-6),
            effort,
            web_mode.as_str(),
            parsed_external_calls.len(),
            hit
        );

        let finish_reason = if parsed_external_calls.is_empty() { "stop" } else { "tool_calls" };
        let oa_calls: Vec<serde_json::Value> = parsed_external_calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                serde_json::json!({
                    "index": i,
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.name,
                        "arguments": serde_json::Value::Object(c.arguments.clone()).to_string(),
                    }
                })
            })
            .collect();

        if req.stream {
            if !oa_calls.is_empty() {
                let tc_chunk = StreamChunk {
                    id: "chatcmpl-fastqwen".to_string(),
                    object: "chat.completion.chunk",
                    model: model_name.clone(),
                    choices: vec![StreamChoice {
                        index: 0,
                        delta: DeltaContent {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: Some(oa_calls),
                        },
                        finish_reason: None,
                    }],
                };
                let _ = stream.write_all(format!("data: {}\n\n", serde_json::to_string(&tc_chunk)?).as_bytes());
            }
            let end_chunk = StreamChunk {
                id: "chatcmpl-fastqwen".to_string(),
                object: "chat.completion.chunk",
                model: model_name,
                choices: vec![StreamChoice {
                    index: 0,
                    delta: DeltaContent { role: None, content: None, reasoning_content: None, tool_calls: None },
                    finish_reason: Some(finish_reason.to_string()),
                }],
            };
            let _ = stream.write_all(format!("data: {}\n\ndata: [DONE]\n\n", serde_json::to_string(&end_chunk)?).as_bytes());
            let _ = stream.flush();
        } else {
            let mut msg_obj = serde_json::Map::new();
            msg_obj.insert("role".to_string(), serde_json::Value::String("assistant".to_string()));
            if !full_reasoning.is_empty() {
                msg_obj.insert("reasoning_content".to_string(), serde_json::Value::String(full_reasoning));
            }
            if oa_calls.is_empty() {
                msg_obj.insert("content".to_string(), serde_json::Value::String(full_text));
            } else {
                msg_obj.insert(
                    "content".to_string(),
                    if full_text.is_empty() {
                        serde_json::Value::Null
                    } else {
                        serde_json::Value::String(full_text)
                    },
                );
                msg_obj.insert("tool_calls".to_string(), serde_json::Value::Array(oa_calls));
            }
            let resp_json = serde_json::json!({
                "id": "chatcmpl-fastqwen",
                "object": "chat.completion",
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": serde_json::Value::Object(msg_obj),
                    "finish_reason": finish_reason
                }]
            })
            .to_string();
            return send_json(&mut stream, "200 OK", &resp_json);
        }
        return Ok(());
    }

    // --- 4. Serve Built FQ-CHAT Static SPA ---
    if method == "GET" && try_serve_static(&mut stream, web_dist, full_path)? {
        return Ok(());
    }

    send_json(&mut stream, "404 Not Found", r#"{"error":"route not found"}"#)
}

fn detect_lan_ip() -> Option<String> {
    let sock = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    let ip = sock.local_addr().ok()?.ip();
    if !ip.is_loopback() {
        Some(ip.to_string())
    } else {
        None
    }
}

pub fn run_http_server(
    eng: &mut Qwen4Engine,
    mut mtp_head: Option<&mut MtpHead>,
    tok: &QwenTokenizer,
    port: u16,
    default_thinking: bool,
    draft_k: usize,
) -> Result<()> {
    let store = ChatStore::open("fq_chats")?;
    let wiki = WikiStore::open("fq_wiki")?;
    let worlds = WorldStore::open("fq_worlds")?;
    let code_wiki = CodeWikiStore::new("fq_code_wiki")?;
    let code_projects = CodeProjectStore::new("fq_projects")?;
    let web_dist = PathBuf::from("web").join("dist");
    let bind_addr = format!("0.0.0.0:{}", port);
    let listener = TcpListener::bind(&bind_addr)?;
    let lan_ip = detect_lan_ip();
    println!("==================================================================");
    println!("  FQ-CHAT + FastQwen 35B-A3B LIVE -> http://127.0.0.1:{}/", port);
    if let Some(ref ip) = lan_ip {
        println!("  Phone / LAN (same Wi-Fi)        -> http://{}:{}/", ip, port);
    }
    println!("  OpenAI API endpoint             -> http://127.0.0.1:{}/v1/chat/completions", port);
    println!(
        "  Thinking default: {} | Max Context: {} tok | Native MTP: {} (K={})",
        default_thinking,
        eng.cfg.max_ctx,
        mtp_head.is_some(),
        draft_k
    );
    println!("==================================================================");
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                if let Err(e) = handle_client(
                    stream,
                    eng,
                    mtp_head.as_deref_mut(),
                    tok,
                    &store,
                    &wiki,
                    &worlds,
                    &code_wiki,
                    &code_projects,
                    &web_dist,
                    default_thinking,
                    draft_k,
                ) {
                    eprintln!("[HTTP error] {}", e);
                }
            }
            Err(e) => eprintln!("[Accept error] {}", e),
        }
    }
    Ok(())
}

// ============================================================================
// FastQwen Code HTTP + SSE Routes (/api/code/*)
// ============================================================================
fn parse_query_param(full_path: &str, key: &str) -> Option<String> {
    let qs = full_path.split_once('?')?.1;
    for pair in qs.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(
                    urlencoding::decode(v)
                        .unwrap_or_else(|_| std::borrow::Cow::Borrowed(v))
                        .into_owned(),
                );
            }
        }
    }
    None
}

fn decode_url_seg(raw: &str) -> String {
    urlencoding::decode(raw)
        .unwrap_or_else(|_| std::borrow::Cow::Borrowed(raw))
        .into_owned()
}

#[derive(Deserialize, Default)]
struct CreateCodeProjectReq {
    name: String,
    root_path: String,
    #[serde(default)]
    verify_cmd: String,
    #[serde(default)]
    full_access: bool,
}

#[derive(Deserialize, Default)]
struct UpdateCodeProjectReq {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    root_path: Option<String>,
    #[serde(default)]
    verify_cmd: Option<String>,
    #[serde(default)]
    full_access: Option<bool>,
}

#[derive(Deserialize, Default)]
struct CodeVerifyReq {
    #[serde(default)]
    cmd: Option<String>,
}

#[derive(Deserialize, Default)]
struct CodeWikiWriteReq {
    #[serde(default)]
    content: String,
}

#[derive(Deserialize, Default)]
struct CreateCodeChatReq {
    #[serde(default)]
    title: Option<String>,
}

#[derive(Deserialize, Default)]
struct CodeSendReq {
    #[serde(default)]
    content: String,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    web_mode: Option<String>,
    #[serde(default)]
    full_access: Option<bool>,
    #[serde(default)]
    approve_plan: Option<bool>,
    #[serde(default)]
    images: Vec<String>,
    #[serde(default)]
    thinking: Option<bool>,
}

fn append_project_log(proj_dir: &Path, line: &str) {
    let log_path = proj_dir.join("agent.log");
    if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(&log_path) {
        let _ = writeln!(f, "[{}] {}", now_unix_ms(), line);
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_code_routes(
    method: &str,
    full_path: &str,
    path: &str,
    body: &[u8],
    stream: &mut TcpStream,
    eng: &mut Qwen4Engine,
    mut mtp_head: Option<&mut MtpHead>,
    tok: &QwenTokenizer,
    code_wiki: &CodeWikiStore,
    code_projects: &CodeProjectStore,
    draft_k: usize,
) -> Result<()> {
    // 1. Scan PC Environment
    if method == "POST" && path == "/api/code/env/scan" {
        let env_md = scan_pc_environment();
        code_wiki.write_global_page("env_map", &env_md)?;
        let payload = serde_json::json!({ "ok": true, "env_map": env_md }).to_string();
        return send_json(stream, "200 OK", &payload);
    }

    // 2. Code Wiki list & CRUD (/api/code/wiki, /api/code/wiki/:scope/:slug)
    if method == "GET" && path == "/api/code/wiki" {
        let pid = parse_query_param(full_path, "project_id");
        let global = code_wiki.list_global_pages().unwrap_or_default();
        let skills = code_wiki.list_skills().unwrap_or_default();
        let project = pid
            .as_deref()
            .filter(|s| !s.is_empty())
            .and_then(|p| code_projects.list_project_wiki(p).ok())
            .unwrap_or_default();
        let payload = serde_json::json!({
            "global": global,
            "skills": skills,
            "project": project,
        })
        .to_string();
        return send_json(stream, "200 OK", &payload);
    }

    if let Some(rest) = path.strip_prefix("/api/code/wiki/") {
        if let Some((raw_scope, raw_slug)) = rest.split_once('/') {
            let scope = decode_url_seg(raw_scope);
            let slug = decode_url_seg(raw_slug);
            let pid = parse_query_param(full_path, "project_id");
            if method == "GET" {
                let res = match scope.as_str() {
                    "global" => code_wiki.read_global_page(&slug),
                    "skill" | "skills" => code_wiki.read_skill(&slug),
                    "project" => match pid.as_deref() {
                        Some(p) if !p.is_empty() => code_projects.read_project_wiki(p, &slug),
                        _ => Err(anyhow::anyhow!("project_id query param required")),
                    },
                    _ => Err(anyhow::anyhow!("invalid scope")),
                };
                return match res {
                    Ok(content) => send_json(
                        stream,
                        "200 OK",
                        &serde_json::json!({ "scope": scope, "slug": slug, "content": content }).to_string(),
                    ),
                    Err(e) => send_json(
                        stream,
                        "404 Not Found",
                        &serde_json::json!({ "error": e.to_string() }).to_string(),
                    ),
                };
            }
            if method == "PUT" {
                let req: CodeWikiWriteReq = serde_json::from_slice(body).unwrap_or_default();
                let res = match scope.as_str() {
                    "global" => code_wiki.write_global_page(&slug, &req.content),
                    "skill" | "skills" => code_wiki.write_skill(&slug, &req.content),
                    "project" => match pid.as_deref() {
                        Some(p) if !p.is_empty() => code_projects.write_project_wiki(p, &slug, &req.content),
                        _ => Err(anyhow::anyhow!("project_id query param required")),
                    },
                    _ => Err(anyhow::anyhow!("invalid scope")),
                };
                return match res {
                    Ok(()) => send_json(stream, "200 OK", r#"{"ok":true}"#),
                    Err(e) => send_json(
                        stream,
                        "400 Bad Request",
                        &serde_json::json!({ "error": e.to_string() }).to_string(),
                    ),
                };
            }
            if method == "DELETE" {
                let res = match scope.as_str() {
                    "global" => code_wiki.delete_global_page(&slug),
                    "skill" | "skills" => code_wiki.delete_skill(&slug),
                    "project" => match pid.as_deref() {
                        Some(p) if !p.is_empty() => code_projects.delete_project_wiki(p, &slug),
                        _ => Err(anyhow::anyhow!("project_id query param required")),
                    },
                    _ => Err(anyhow::anyhow!("invalid scope")),
                };
                return match res {
                    Ok(()) => send_json(stream, "200 OK", r#"{"ok":true}"#),
                    Err(e) => send_json(
                        stream,
                        "400 Bad Request",
                        &serde_json::json!({ "error": e.to_string() }).to_string(),
                    ),
                };
            }
        }
    }

    // 3. Projects CRUD (/api/code/projects)
    if method == "GET" && path == "/api/code/projects" {
        let projects = code_projects.list_projects().unwrap_or_default();
        return send_json(stream, "200 OK", &serde_json::json!({ "projects": projects }).to_string());
    }

    if method == "POST" && path == "/api/code/projects" {
        let req: CreateCodeProjectReq = serde_json::from_slice(body)?;
        if req.name.trim().is_empty() || req.root_path.trim().is_empty() {
            return send_json(stream, "400 Bad Request", r#"{"error":"name and root_path are required"}"#);
        }
        return match code_projects.create_project(
            req.name.trim(),
            req.root_path.trim(),
            req.verify_cmd.trim(),
            req.full_access,
        ) {
            Ok(project) => send_json(stream, "200 OK", &serde_json::json!({ "project": project }).to_string()),
            Err(e) => send_json(stream, "400 Bad Request", &serde_json::json!({ "error": e.to_string() }).to_string()),
        };
    }

    // 4. Per-project subroutes (/api/code/projects/:pid/...)
    if let Some(rest) = path.strip_prefix("/api/code/projects/") {
        let segs: Vec<String> = rest.split('/').filter(|s| !s.is_empty()).map(decode_url_seg).collect();
        if segs.is_empty() {
            return send_json(stream, "404 Not Found", r#"{"error":"missing project id"}"#);
        }
        let pid = &segs[0];

        if segs.len() == 1 {
            if method == "PATCH" {
                let req: UpdateCodeProjectReq = serde_json::from_slice(body).unwrap_or_default();
                let cur = match code_projects.get_project(pid) {
                    Ok(p) => p,
                    Err(e) => return send_json(stream, "404 Not Found", &serde_json::json!({ "error": e.to_string() }).to_string()),
                };
                let new_name = req.name.unwrap_or(cur.name);
                let new_root = req.root_path.unwrap_or(cur.root_path);
                let new_verify = req.verify_cmd.unwrap_or(cur.verify_cmd);
                let new_full = req.full_access.unwrap_or(cur.full_access);
                return match code_projects.update_project(pid, &new_name, &new_root, &new_verify, new_full) {
                    Ok(project) => send_json(stream, "200 OK", &serde_json::json!({ "project": project }).to_string()),
                    Err(e) => send_json(stream, "400 Bad Request", &serde_json::json!({ "error": e.to_string() }).to_string()),
                };
            }
            if method == "DELETE" {
                return match code_projects.delete_project(pid) {
                    Ok(()) => send_json(stream, "200 OK", r#"{"ok":true}"#),
                    Err(e) => send_json(stream, "400 Bad Request", &serde_json::json!({ "error": e.to_string() }).to_string()),
                };
            }
        }

        if segs.len() == 2 && segs[1] == "reindex" && method == "POST" {
            return match code_projects.reindex_project(pid) {
                Ok(code_map) => send_json(
                    stream,
                    "200 OK",
                    &serde_json::json!({ "ok": true, "chars": code_map.len(), "code_map": code_map }).to_string(),
                ),
                Err(e) => send_json(stream, "400 Bad Request", &serde_json::json!({ "error": e.to_string() }).to_string()),
            };
        }

        if segs.len() == 2 && segs[1] == "verify" && method == "POST" {
            let req: CodeVerifyReq = serde_json::from_slice(body).unwrap_or_default();
            let proj = match code_projects.get_project(pid) {
                Ok(p) => p,
                Err(e) => return send_json(stream, "404 Not Found", &serde_json::json!({ "error": e.to_string() }).to_string()),
            };
            let cmd = req
                .cmd
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| proj.verify_cmd.clone());
            if cmd.trim().is_empty() {
                return send_json(stream, "400 Bad Request", r#"{"error":"verify_cmd is empty"}"#);
            }
            let (exit_code, output) = run_verify_command(&proj.root_path, &cmd, 120);
            return send_json(
                stream,
                "200 OK",
                &serde_json::json!({ "exit_code": exit_code, "ok": exit_code == 0, "output": output }).to_string(),
            );
        }

        // Chats under project: /api/code/projects/:pid/chats
        if segs.len() == 2 && segs[1] == "chats" {
            if method == "GET" {
                let chats = code_projects.list_chats(pid).unwrap_or_default();
                return send_json(stream, "200 OK", &serde_json::json!({ "chats": chats }).to_string());
            }
            if method == "POST" {
                let req: CreateCodeChatReq = serde_json::from_slice(body).unwrap_or_default();
                return match code_projects.create_chat(pid, req.title.as_deref()) {
                    Ok(session) => send_json(stream, "200 OK", &serde_json::json!({ "session": session }).to_string()),
                    Err(e) => send_json(stream, "400 Bad Request", &serde_json::json!({ "error": e.to_string() }).to_string()),
                };
            }
        }

        // Single chat: /api/code/projects/:pid/chats/:cid
        if segs.len() == 3 && segs[1] == "chats" {
            let cid = &segs[2];
            if method == "GET" {
                return match code_projects.load_chat(pid, cid) {
                    Ok(session) => send_json(stream, "200 OK", &serde_json::json!({ "session": session }).to_string()),
                    Err(e) => send_json(stream, "404 Not Found", &serde_json::json!({ "error": e.to_string() }).to_string()),
                };
            }
            if method == "DELETE" {
                return match code_projects.delete_chat(pid, cid) {
                    Ok(()) => send_json(stream, "200 OK", r#"{"ok":true}"#),
                    Err(e) => send_json(stream, "400 Bad Request", &serde_json::json!({ "error": e.to_string() }).to_string()),
                };
            }
        }

        // Rollback checkpoint: /api/code/projects/:pid/chats/:cid/rollback/:cp_id
        if segs.len() == 5 && segs[1] == "chats" && segs[3] == "rollback" && method == "POST" {
            let cid = &segs[2];
            let cp_id = &segs[4];
            let proj_dir = code_projects.project_dir(pid);
            return match CheckpointStore::rollback(&proj_dir, cp_id) {
                Ok(restored) => {
                    let mut session = code_projects.load_chat(pid, cid)?;
                    for cp in &mut session.checkpoints {
                        if cp.id == *cp_id {
                            cp.rolled_back = true;
                        }
                    }
                    session.updated_at = now_unix_ms();
                    code_projects.save_chat(&session)?;
                    send_json(
                        stream,
                        "200 OK",
                        &serde_json::json!({ "ok": true, "restored": restored, "session": session }).to_string(),
                    )
                }
                Err(e) => send_json(
                    stream,
                    "400 Bad Request",
                    &serde_json::json!({ "error": e.to_string() }).to_string(),
                ),
            };
        }

        // SSE Agent Loop: /api/code/projects/:pid/chats/:cid/send
        if segs.len() == 4 && segs[1] == "chats" && segs[3] == "send" && method == "POST" {
            let cid = &segs[2];
            let req: CodeSendReq = serde_json::from_slice(body)?;
            let project = match code_projects.get_project(pid) {
                Ok(p) => p,
                Err(e) => return send_json(stream, "404 Not Found", &serde_json::json!({ "error": e.to_string() }).to_string()),
            };
            let mut session = match code_projects.load_chat(pid, cid) {
                Ok(s) => s,
                Err(e) => return send_json(stream, "404 Not Found", &serde_json::json!({ "error": e.to_string() }).to_string()),
            };

            let mode = CodeMode::parse(req.mode.as_deref().or(Some(session.mode.as_str())));
            let web_mode = WebMode::parse(req.web_mode.as_deref().or(Some(session.web_mode.as_str())));
            let full_access = req.full_access.unwrap_or(project.full_access);
            let thinking = req.thinking.unwrap_or(true);

            session.mode = mode.as_str().to_string();
            session.web_mode = web_mode.as_str().to_string();
            if req.approve_plan.unwrap_or(false) {
                session.plan_approved = true;
            }
            if session.messages.is_empty() && !req.content.trim().is_empty() {
                let auto_title: String = req.content.trim().chars().take(48).collect();
                session.title = auto_title;
            }

            let history_before = session.messages.clone();
            session.messages.push(CodeChatMsg {
                role: "user".to_string(),
                content: req.content.clone(),
                thinking: String::new(),
                mode: mode.as_str().to_string(),
                images: req.images.clone(),
                tool_traces: Vec::new(),
                checkpoint_id: None,
                diffs: Vec::new(),
                tok_s: 0.0,
                ts: now_unix_ms(),
            });
            session.updated_at = now_unix_ms();
            let _ = code_projects.save_chat(&session);

            // Encode attached vision images (reusing FastQwen mmproj encoder!)
            let mut vis_queue: Vec<Vec<f32>> = Vec::new();
            let mut user_text_with_vis = String::new();
            for img_id in &req.images {
                match load_or_encode_image_vis(eng, img_id) {
                    Ok(vecs) => {
                        let n = vecs.len();
                        user_text_with_vis.push_str("<|vision_start|>");
                        for _ in 0..n {
                            user_text_with_vis.push_str("<|image_pad|>");
                        }
                        user_text_with_vis.push_str("<|vision_end|>\n");
                        vis_queue.extend(vecs);
                    }
                    Err(e) => {
                        user_text_with_vis.push_str(&format!("[Vision error {}: {}]\n", img_id, e));
                    }
                }
            }
            user_text_with_vis.push_str(&req.content);

            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
            stream.write_all(hdr.as_bytes())?;

            let proj_dir = code_projects.project_dir(pid);
            let label: String = req.content.trim().chars().take(60).collect();
            let mut checkpoint = CheckpointStore::begin(&proj_dir, &label)?;

            let init_prefix = build_code_system_blocks(
                mode,
                web_mode,
                &project,
                code_projects,
                code_wiki,
                &session.plan,
                session.plan_approved,
            );
            let static_sys = init_prefix.static_system_block;
            let dynamic_sys = init_prefix.dynamic_system_block;

            let max_ctx = eng.cfg.max_ctx;
            let max_rounds: usize = if mode == CodeMode::Plan { 4 } else { 18 };
            let turn_start = Instant::now();
            let prompt_preview: String = req.content.chars().take(120).collect::<String>().replace('\n', " ");
            append_project_log(
                &proj_dir,
                &format!(
                    "TURN_START chat={} mode={} web={} full_access={} thinking={} prompt=\"{}\"",
                    cid,
                    mode.as_str(),
                    web_mode.as_str(),
                    full_access,
                    thinking,
                    prompt_preview
                ),
            );
            let mut rounds: Vec<RoundToolTurn> = Vec::new();
            let mut turn_traces: Vec<CodeToolTrace> = Vec::new();
            let mut turn_diffs: Vec<FileDiffEntry> = Vec::new();
            let mut full_thinking = String::new();
            let mut final_content = String::new();
            let mut total_gen_tokens: usize = 0;
            let mut total_decode_secs: f64 = 0.0;
            let mut aborted = false;
            let mut had_shell_failure = false;

            for round in 0..max_rounds {
                let (prompt_str, _frozen_prefix) = build_code_agent_prompt(
                    &static_sys,
                    &dynamic_sys,
                    &history_before,
                    &user_text_with_vis,
                    0,
                    &rounds,
                    thinking,
                    false,
                );

                let prompt_ids = tok.encode(&prompt_str, false);
                let limit = max_ctx.saturating_sub(256);
                let prompt_vec = if prompt_ids.len() > limit {
                    let sys_end_pos = prompt_ids
                        .iter()
                        .position(|&id| id == tok.im_end_id)
                        .map(|i| (i + 2).min(prompt_ids.len()))
                        .unwrap_or(0);
                    let keep_sys = sys_end_pos.min(limit / 2);
                    let tail_budget = limit.saturating_sub(keep_sys);
                    let mut v = Vec::with_capacity(keep_sys + tail_budget);
                    v.extend_from_slice(&prompt_ids[..keep_sys]);
                    v.extend_from_slice(&prompt_ids[prompt_ids.len().saturating_sub(tail_budget)..]);
                    v
                } else {
                    prompt_ids
                };
                let prompt_slice = &prompt_vec[..];
                let max_gen = 8192usize.min(max_ctx.saturating_sub(prompt_slice.len() + 2));
                if max_gen < 32 {
                    break;
                }

                eng.vis_overrides.clear();
                if !vis_queue.is_empty() {
                    if let Some(&pad_id) = tok.token_to_id.get("<|image_pad|>") {
                        let mut vi = 0usize;
                        for (pos_idx, &tid) in prompt_slice.iter().enumerate() {
                            if tid == pad_id && vi < vis_queue.len() {
                                eng.vis_overrides.insert(pos_idx, vis_queue[vi].clone());
                                vi += 1;
                            }
                        }
                        if !eng.vis_overrides.is_empty() && round == 0 {
                            eng.invalidate_prefix_cache();
                        }
                    }
                }

                let t_pf = Instant::now();
                let save_prefix_at = align_prefix_tokens_4(prompt_slice.len().saturating_sub(4));
                let (next_tok, newly_prefilled) = eng.prefill_cached_with_prefix_save(
                    prompt_slice,
                    mtp_head.as_deref_mut(),
                    save_prefix_at,
                )?;
                let pf_ms = t_pf.elapsed().as_millis() as u64;
                eng.vis_overrides.clear();

                let mut utf8_buf: Vec<u8> = Vec::new();
                let mut round_raw_content = String::new();
                let mut round_thinking = String::new();
                let mut in_thought = thinking;
                let mut in_tool_call = false;
                let mut trim_leading_nl = true;
                let think_start = Instant::now();
                let mut thought_done_sent = !thinking;
                let t_round_dec = Instant::now();
                let think_budget = if thinking { Some(4096usize) } else { None };
                let temp = if mode == CodeMode::Sherlock { 0.45 } else { 0.30 };

                let (round_gen, _) = run_generation_loop(
                    eng,
                    mtp_head.as_deref_mut(),
                    tok,
                    next_tok,
                    prompt_slice.len(),
                    max_gen,
                    max_ctx,
                    temp,
                    10,
                    0.20,
                    draft_k,
                    think_budget,
                    |tid, cur_gen, _| {
                        if tid == tok.think_start_id {
                            in_thought = true;
                            trim_leading_nl = true;
                            return true;
                        }
                        if tid == tok.think_end_id {
                            in_thought = false;
                            trim_leading_nl = true;
                            utf8_buf.clear();
                            if !thought_done_sent {
                                thought_done_sent = true;
                                let ms = think_start.elapsed().as_millis() as u64;
                                if !send_sse_event(
                                    stream,
                                    "thought_done",
                                    &serde_json::json!({ "think_ms": ms }).to_string(),
                                ) {
                                    aborted = true;
                                    return false;
                                }
                            }
                            return true;
                        }
                        if tid == tok.tool_call_start_id {
                            in_thought = false;
                            in_tool_call = true;
                            round_raw_content.push_str("<tool_call>");
                            utf8_buf.clear();
                            return true;
                        }
                        if tid == tok.tool_call_end_id {
                            in_tool_call = false;
                            round_raw_content.push_str("</tool_call>");
                            utf8_buf.clear();
                            return true;
                        }
                        utf8_buf.extend_from_slice(&tok.decode_token_bytes(tid));
                        if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                            let mut piece = s.to_string();
                            utf8_buf.clear();
                            if trim_leading_nl && !in_tool_call {
                                let trimmed = piece.trim_start_matches('\n');
                                if trimmed.is_empty() {
                                    return true;
                                }
                                piece = trimmed.to_string();
                                trim_leading_nl = false;
                            }
                            if in_tool_call {
                                round_raw_content.push_str(&piece);
                                return true;
                            }
                            let el = (total_decode_secs + t_round_dec.elapsed().as_secs_f64()).max(1e-4);
                            let live_ts = (((total_gen_tokens + cur_gen) as f64 / el) * 10.0).round() / 10.0;
                            if in_thought {
                                round_thinking.push_str(&piece);
                                if !send_sse_event(
                                    stream,
                                    "delta",
                                    &serde_json::json!({ "reasoning": piece, "tok_s": live_ts, "round": round + 1 }).to_string(),
                                ) {
                                    aborted = true;
                                    return false;
                                }
                            } else {
                                round_raw_content.push_str(&piece);
                                if !send_sse_event(
                                    stream,
                                    "delta",
                                    &serde_json::json!({ "content": piece, "tok_s": live_ts, "round": round + 1 }).to_string(),
                                ) {
                                    aborted = true;
                                    return false;
                                }
                            }
                        }
                        true
                    },
                );

                let round_dec_s = t_round_dec.elapsed().as_secs_f64();
                total_gen_tokens += round_gen;
                total_decode_secs += round_dec_s;
                if !round_thinking.trim().is_empty() {
                    if !full_thinking.is_empty() {
                        full_thinking.push_str("\n---\n");
                    }
                    full_thinking.push_str(round_thinking.trim());
                }
                if aborted {
                    let (clean_partial, _) = extract_qwen4_tool_calls(&round_raw_content);
                    if !clean_partial.trim().is_empty() {
                        final_content = clean_partial.trim().to_string();
                    }
                    break;
                }

                let (clean_text, calls) = extract_qwen4_tool_calls(&round_raw_content);
                append_project_log(
                    &proj_dir,
                    &format!(
                        "ROUND r={} prompt_tok={} new_pf={} pf_ms={} gen_tok={} dec_ms={} tok_s={:.1} think_c={} text_c={} calls={}",
                        round + 1,
                        prompt_slice.len(),
                        newly_prefilled,
                        pf_ms,
                        round_gen,
                        (round_dec_s * 1000.0) as u64,
                        if round_dec_s > 1e-4 { round_gen as f64 / round_dec_s } else { 0.0 },
                        round_thinking.len(),
                        clean_text.len(),
                        calls.len(),
                    ),
                );
                if calls.is_empty() {
                    final_content = clean_text.trim().to_string();
                    break;
                }

                let mut round_outputs: Vec<(String, String)> = Vec::new();
                for call in &calls {
                    let trace_id = format!("r{}_{}", round + 1, call.id);
                    let args_preview: String = serde_json::to_string(&call.arguments)
                        .unwrap_or_default()
                        .chars()
                        .take(180)
                        .collect();
                    if !send_sse_event(
                        stream,
                        "tool_call",
                        &serde_json::json!({
                            "id": trace_id,
                            "name": call.name,
                            "args_preview": args_preview,
                            "round": round + 1,
                        })
                        .to_string(),
                    ) {
                        aborted = true;
                        break;
                    }

                    let t_tool = Instant::now();
                    let exec_res = {
                        let mut ctx = ToolExecContext {
                            project: &project,
                            projects: code_projects,
                            wiki: code_wiki,
                            checkpoint: &mut checkpoint,
                            plan: &mut session.plan,
                            plan_only: mode == CodeMode::Plan,
                            web_mode,
                            full_access,
                        };
                        execute_code_tool(call, &mut ctx)
                    };
                    let dur_ms = t_tool.elapsed().as_millis() as u64;
                    let out_preview: String = exec_res.output.chars().take(1200).collect();

                    let mut tool_out_for_model = exec_res.output;
                    if let Some(code) = exec_res.shell_exit_code {
                        if code != 0 {
                            had_shell_failure = true;
                        } else if had_shell_failure {
                            had_shell_failure = false;
                            tool_out_for_model.push_str(
                                "\n[Hint: a previous command failed and now passed; if the root cause is non-obvious, log a short note to mistakes.md via code_wiki_write.]",
                            );
                        }
                    }

                    let _ = send_sse_event(
                        stream,
                        "tool_done",
                        &serde_json::json!({
                            "id": trace_id,
                            "name": call.name,
                            "summary": exec_res.summary,
                            "output_preview": out_preview,
                            "ok": exec_res.ok,
                            "duration_ms": dur_ms,
                        })
                        .to_string(),
                    );

                    if let Some(diff) = exec_res.diff {
                        let _ = send_sse_event(stream, "file_diff", &serde_json::to_string(&diff)?);
                        turn_diffs.push(diff);
                    }
                    if exec_res.plan_changed {
                        let _ = send_sse_event(
                            stream,
                            "plan_update",
                            &serde_json::json!({ "plan": session.plan }).to_string(),
                        );
                        let _ = code_projects.save_chat(&session);
                    }

                    append_project_log(
                        &proj_dir,
                        &format!(
                            "TOOL id={} name={} ok={} ms={} out_c={} exit={:?} args={}",
                            trace_id,
                            call.name,
                            exec_res.ok,
                            dur_ms,
                            tool_out_for_model.len(),
                            exec_res.shell_exit_code,
                            args_preview.replace('\n', " "),
                        ),
                    );
                    turn_traces.push(CodeToolTrace {
                        id: trace_id,
                        name: call.name.clone(),
                        args_preview,
                        output_preview: out_preview,
                        ok: exec_res.ok,
                        duration_ms: dur_ms,
                    });
                    round_outputs.push((call.name.clone(), tool_out_for_model));
                }

                if aborted {
                    break;
                }
                rounds.push(RoundToolTurn {
                    assistant_raw: round_raw_content,
                    tool_outputs: round_outputs,
                });
                if round + 1 == max_rounds {
                    final_content = clean_text.trim().to_string();
                }
            }

            // If we exhausted max_rounds while still calling tools and got empty final_content,
            // run 1 concise wrap-up turn (no thinking) so the user ALWAYS gets a written summary/plan.
            if !aborted && final_content.is_empty() && !rounds.is_empty() {
                rounds.push(RoundToolTurn {
                    assistant_raw: String::new(),
                    tool_outputs: vec![(
                        "system".to_string(),
                        "Tool round limit reached. Do NOT call any more tools. Write your final response/plan for the user now.".to_string(),
                    )],
                });
                let (wrap_prompt, _) = build_code_agent_prompt(
                    &static_sys,
                    &dynamic_sys,
                    &history_before,
                    &user_text_with_vis,
                    0,
                    &rounds,
                    false,
                    false,
                );
                let wrap_ids = tok.encode(&wrap_prompt, false);
                let limit = max_ctx.saturating_sub(256);
                let wrap_slice = if wrap_ids.len() > limit {
                    &wrap_ids[wrap_ids.len() - limit..]
                } else {
                    &wrap_ids[..]
                };
                if let Ok((next_tok, _)) = eng.prefill_cached_with_prefix_save(
                    wrap_slice,
                    mtp_head.as_deref_mut(),
                    align_prefix_tokens_4(wrap_slice.len().saturating_sub(4)),
                ) {
                    let mut utf8_buf: Vec<u8> = Vec::new();
                    let mut wrap_text = String::new();
                    let t_w = Instant::now();
                    let (w_gen, _) = run_generation_loop(
                        eng,
                        mtp_head.as_deref_mut(),
                        tok,
                        next_tok,
                        wrap_slice.len(),
                        2048.min(max_ctx.saturating_sub(wrap_slice.len() + 2)),
                        max_ctx,
                        0.30,
                        10,
                        0.20,
                        draft_k,
                        None,
                        |tid, cur_gen, _| {
                            if tid == tok.think_start_id || tid == tok.think_end_id || tid == tok.tool_call_start_id || tid == tok.tool_call_end_id {
                                return true;
                            }
                            utf8_buf.extend_from_slice(&tok.decode_token_bytes(tid));
                            if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                                let piece = s.to_string();
                                utf8_buf.clear();
                                wrap_text.push_str(&piece);
                                let el = (total_decode_secs + t_w.elapsed().as_secs_f64()).max(1e-4);
                                let live_ts = (((total_gen_tokens + cur_gen) as f64 / el) * 10.0).round() / 10.0;
                                if !send_sse_event(
                                    stream,
                                    "delta",
                                    &serde_json::json!({ "content": piece, "tok_s": live_ts, "round": max_rounds + 1 }).to_string(),
                                ) {
                                    aborted = true;
                                    return false;
                                }
                            }
                            true
                        },
                    );
                    total_gen_tokens += w_gen;
                    total_decode_secs += t_w.elapsed().as_secs_f64();
                    let (clean_wrap, _) = extract_qwen4_tool_calls(&wrap_text);
                    final_content = clean_wrap.trim().to_string();
                }
            }

            append_project_log(
                &proj_dir,
                &format!(
                    "TURN_END rounds={} total_ms={} content_c={} plan_steps={} aborted={}",
                    rounds.len(),
                    turn_start.elapsed().as_millis(),
                    final_content.len(),
                    session.plan.len(),
                    aborted
                ),
            );

            let cp_meta = checkpoint.finalize()?;
            let cp_id_opt = cp_meta.as_ref().map(|m| m.id.clone());
            if let Some(ref cp) = cp_meta {
                let _ = send_sse_event(stream, "checkpoint", &serde_json::to_string(cp)?);
                session.checkpoints.push(cp.clone());
            }

            let avg_tok_s = if total_decode_secs > 1e-4 {
                ((total_gen_tokens as f64 / total_decode_secs) * 10.0).round() / 10.0
            } else {
                0.0
            };

            session.messages.push(CodeChatMsg {
                role: "assistant".to_string(),
                content: final_content,
                thinking: full_thinking,
                mode: mode.as_str().to_string(),
                images: Vec::new(),
                tool_traces: turn_traces,
                checkpoint_id: cp_id_opt,
                diffs: turn_diffs,
                tok_s: avg_tok_s,
                ts: now_unix_ms(),
            });
            session.updated_at = now_unix_ms();
            let _ = code_projects.save_chat(&session);

            let _ = send_sse_event(
                stream,
                "done",
                &serde_json::json!({
                    "session": session,
                    "tok_s": avg_tok_s,
                    "checkpoint": cp_meta,
                })
                .to_string(),
            );
            return Ok(());
        }
    }

    send_json(stream, "404 Not Found", r#"{"error":"unknown /api/code endpoint"}"#)
}

// ============================================================================
// FastQwen PC Computer Use (/api/pc/run, /api/pc/screen/:name)
// ============================================================================
struct VisionDaemon {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
}

static VISION_DAEMON: OnceLock<Mutex<Option<VisionDaemon>>> = OnceLock::new();

fn encode_vis_fast(eng: &mut Qwen4Engine, img_path: &Path, vis_path: &Path) -> Result<Vec<Vec<f32>>> {
    let Some(mmproj) = eng.mmproj_path.clone() else {
        anyhow::bail!("mmproj-Qwen4-35B-A3B-F16.gguf not found beside model");
    };
    eng.suspend_expert_cache_vram()?;
    let daemon_cell = VISION_DAEMON.get_or_init(|| Mutex::new(None));
    let mut daemon_ok = false;
    if let Ok(mut guard) = daemon_cell.lock() {
        if guard.is_none() {
            if let Ok(mut child) = std::process::Command::new("python")
                .args(["-u", "tools/vision_encode.py", "--daemon", &mmproj])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .spawn()
            {
                if let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) {
                    let mut reader = BufReader::new(stdout);
                    let mut ready_line = String::new();
                    if reader.read_line(&mut ready_line).is_ok() && ready_line.starts_with("READY") {
                        *guard = Some(VisionDaemon { child, stdin, stdout: reader });
                    } else {
                        let _ = child.kill();
                    }
                }
            }
        }
        if let Some(ref mut d) = *guard {
            let req_line = format!("{}\t{}\n", img_path.to_string_lossy(), vis_path.to_string_lossy());
            let mut resp_line = String::new();
            if d.stdin.write_all(req_line.as_bytes()).is_ok()
                && d.stdin.flush().is_ok()
                && d.stdout.read_line(&mut resp_line).is_ok()
                && resp_line.starts_with("OK")
            {
                daemon_ok = true;
            } else {
                let _ = d.child.kill();
                *guard = None;
            }
        }
    }
    if !daemon_ok {
        let out = std::process::Command::new("python")
            .args([
                "tools/vision_encode.py",
                &mmproj,
                &img_path.to_string_lossy(),
                &vis_path.to_string_lossy(),
            ])
            .output()?;
        if !out.status.success() {
            let _ = eng.resume_expert_cache_vram();
            anyhow::bail!("vision_encode.py failed: {}", String::from_utf8_lossy(&out.stderr).trim());
        }
    }
    let _ = eng.resume_expert_cache_vram();

    let raw = fs::read(vis_path)?;
    if raw.len() < 8 {
        anyhow::bail!("corrupt .vis output");
    }
    let n_vis = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    let dim = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    if dim != eng.cfg.n_embd || raw.len() < 8 + n_vis * dim * 4 {
        anyhow::bail!("vision embedding dim mismatch ({} vs {})", dim, eng.cfg.n_embd);
    }
    let mut vecs = Vec::with_capacity(n_vis);
    let mut off = 8usize;
    for _ in 0..n_vis {
        let mut v = Vec::with_capacity(dim);
        for _ in 0..dim {
            v.push(f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]));
            off += 4;
        }
        vecs.push(v);
    }
    Ok(vecs)
}

struct HoloServerGuard {
    child: std::process::Child,
}

impl Drop for HoloServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn find_holo_paths() -> Option<(PathBuf, PathBuf, PathBuf)> {
    let home = std::env::var("USERPROFILE").ok()?;
    let model_dir = PathBuf::from(&home)
        .join(".lmstudio")
        .join("models")
        .join("Hcompany")
        .join("Holo-3.1-4B-GGUF");
    let gguf = model_dir.join("Holo-3.1-4B.Q4_K_M.gguf");
    let mmproj = model_dir.join("Holo-3.1-4B.mmproj-Q8_0.gguf");
    if !gguf.exists() || !mmproj.exists() {
        return None;
    }
    let backends = PathBuf::from(&home)
        .join(".lmstudio")
        .join("extensions")
        .join("backends");
    let mut cuda_dirs: Vec<PathBuf> = fs::read_dir(&backends)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|s| s.contains("nvidia-cuda12"))
                    .unwrap_or(false)
                && p.join("llama-server.exe").exists()
        })
        .collect();
    cuda_dirs.sort();
    let srv = cuda_dirs.last()?.join("llama-server.exe");
    Some((srv, gguf, mmproj))
}

fn start_holo_server() -> Option<HoloServerGuard> {
    let (srv, gguf, mmproj) = find_holo_paths()?;
    let child = std::process::Command::new(&srv)
        .args([
            "-m",
            &gguf.to_string_lossy(),
            "--mmproj",
            &mmproj.to_string_lossy(),
            "--host",
            "127.0.0.1",
            "--port",
            "8081",
            "-ngl",
            "99",
            "-c",
            "4096",
            "--no-webui",
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let guard = HoloServerGuard { child };
    for _ in 0..45 {
        if let Ok(resp) = reqwest::blocking::get("http://127.0.0.1:8081/health") {
            if resp.status().is_success() {
                return Some(guard);
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    drop(guard);
    None
}

#[derive(Deserialize, Default)]
struct PcRunReq {
    #[serde(default)]
    task: String,
    #[serde(default)]
    max_steps: Option<usize>,
    #[serde(default)]
    thinking: Option<bool>,
    #[serde(default)]
    monitor: Option<usize>,
    #[serde(default)]
    history: Vec<PcStepHistory>,
}

#[allow(clippy::too_many_arguments)]
fn handle_pc_routes(
    method: &str,
    path: &str,
    body: &[u8],
    stream: &mut TcpStream,
    eng: &mut Qwen4Engine,
    mut mtp_head: Option<&mut MtpHead>,
    tok: &QwenTokenizer,
    draft_k: usize,
) -> Result<()> {
    if method == "GET" {
        if let Some(raw_name) = path.strip_prefix("/api/pc/screen/") {
            let clean = decode_url_seg(raw_name);
            if clean.is_empty() || clean.contains('/') || clean.contains('\\') || clean.contains("..") {
                return send_json(stream, "400 Bad Request", r#"{"error":"invalid screen name"}"#);
            }
            let fp = Path::new("fq_pc_logs").join(&clean);
            if let Ok(bytes) = fs::read(&fp) {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
                    bytes.len()
                );
                stream.write_all(hdr.as_bytes())?;
                stream.write_all(&bytes)?;
                stream.flush()?;
                return Ok(());
            }
            return send_json(stream, "404 Not Found", r#"{"error":"screen not found"}"#);
        }
    }

    if method == "GET" && path == "/api/pc/monitors" {
        let out = std::process::Command::new("python")
            .env("PYTHONIOENCODING", "utf-8")
            .args(["tools/pc_use.py", "monitors"])
            .output();
        let body_str = out
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| r#"{"monitors":[{"id":0,"label":"Авто (активное окно)","is_primary":false,"w":0,"h":0}]}"#.to_string());
        return send_json(stream, "200 OK", &body_str);
    }

    if method == "GET" && path == "/api/pc/chrome/status" {
        let out = std::process::Command::new("python")
            .env("PYTHONIOENCODING", "utf-8")
            .args(["tools/chrome_cdp.py", "status"])
            .output();
        let body_str = out
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| r#"{"open":false}"#.to_string());
        return send_json(stream, "200 OK", &body_str);
    }

    if method == "POST" && path == "/api/pc/chrome/open" {
        let mon_id = serde_json::from_slice::<serde_json::Value>(body)
            .ok()
            .and_then(|v| v.get("monitor").and_then(|m| m.as_u64()))
            .unwrap_or(0)
            .to_string();
        let out = std::process::Command::new("python")
            .env("PYTHONIOENCODING", "utf-8")
            .args(["tools/chrome_cdp.py", "open", &mon_id])
            .output();
        let body_str = out
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| r#"{"ok":false}"#.to_string());
        return send_json(stream, "200 OK", &body_str);
    }

    if method == "POST" && path == "/api/pc/run" {
        let req: PcRunReq = serde_json::from_slice(body)?;
        let task = req.task.trim().to_string();
        if task.is_empty() {
            return send_json(stream, "400 Bad Request", r#"{"error":"task is empty"}"#);
        }
        let max_steps = match req.max_steps {
            Some(0) | None => usize::MAX,
            Some(n) => n.max(1),
        };
        let thinking = req.thinking.unwrap_or(false);
        let monitor_idx = req.monitor.unwrap_or(0);
        let monitor_arg = monitor_idx.to_string();
        let mut history = req.history;
        let start_step = history.len() + 1;

        let pc_dir = Path::new("fq_pc_logs");
        fs::create_dir_all(pc_dir)?;

        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        stream.write_all(hdr.as_bytes())?;

        append_pc_log(&format!(
            "RUN_START task=\"{}\" max_steps={} thinking={} monitor={} resume_from={}",
            task.chars().take(120).collect::<String>().replace('\n', " "),
            max_steps,
            thinking,
            monitor_idx,
            start_step
        ));

        let max_ctx = eng.cfg.max_ctx;
        let mut final_summary = String::new();
        let mut failsafe_triggered = false;
        let mut prev_ocr_sig = String::new();
        let mut last_action_sig = String::new();
        let mut agent_memory = String::new();

        append_pc_log("PC_MODE winrt_ocr=true vram_cache=full");

        if monitor_idx > 0 {
            let _ = std::process::Command::new("python")
                .env("PYTHONIOENCODING", "utf-8")
                .args(["tools/chrome_cdp.py", "snap", &monitor_arg])
                .output();
        }

        for idx in 0..max_steps {
            let step = start_step + idx;
            let t_step = Instant::now();
            let png_name = format!("screen_step_{}.jpg", step);
            let png_path = pc_dir.join(&png_name);
            let meta_path = pc_dir.join(format!("meta_step_{}.json", step));
            let screen_url = format!("/api/pc/screen/{}?t={}", png_name, now_unix_ms());

            // 1. Capture screen + 0-VRAM Chrome CDP / Windows 11 WinRT OCR (ru + en-US) + SoM badges
            let t_cap = Instant::now();
            let cap_out = std::process::Command::new("python")
                .env("PYTHONIOENCODING", "utf-8")
                .args([
                    "tools/pc_use.py",
                    "capture-ocr",
                    &png_path.to_string_lossy(),
                    &meta_path.to_string_lossy(),
                    &monitor_arg,
                ])
                .output();
            let cap_ms = t_cap.elapsed().as_millis() as u64;
            let meta: PcCaptureMeta = match cap_out {
                Ok(o) if o.status.success() => fs::read_to_string(&meta_path)
                    .ok()
                    .and_then(|s| serde_json::from_str(&s).ok())
                    .unwrap_or(PcCaptureMeta {
                        screen_w: 1920,
                        screen_h: 1080,
                        ..Default::default()
                    }),
                Ok(o) => {
                    let msg = format!("capture-ocr failed: {}", String::from_utf8_lossy(&o.stderr));
                    append_pc_log(&format!("STEP {} ERROR {}", step, msg));
                    let _ = send_sse_event(stream, "error", &serde_json::json!({ "error": msg }).to_string());
                    return Ok(());
                }
                Err(e) => {
                    let msg = format!("capture-ocr spawn error: {}", e);
                    append_pc_log(&format!("STEP {} ERROR {}", step, msg));
                    let _ = send_sse_event(stream, "error", &serde_json::json!({ "error": msg }).to_string());
                    return Ok(());
                }
            };

            let live_screen_src = if !meta.screen_b64.is_empty() {
                meta.screen_b64.clone()
            } else {
                screen_url.clone()
            };

            if !send_sse_event(
                stream,
                "step_screen",
                &serde_json::json!({
                    "step": step,
                    "screen_url": live_screen_src,
                    "active_window": meta.active_window,
                    "mode": meta.mode,
                    "page_url": meta.page_url,
                    "elem_count": meta.elements.len(),
                })
                .to_string(),
            ) {
                append_pc_log(&format!("STEP {} ABORTED by client", step));
                return Ok(());
            }

            // 2. Delta check on CDP DOM/OCR text + build pure-text prompt (0 visual tokens, full 8GB VRAM for Qwen 4!)
            let body_head: String = meta.body_preview.chars().take(800).collect();
            let ocr_sig = format!(
                "{}|{}|{}|{}",
                meta.mode,
                meta.page_url,
                body_head,
                meta.elements
                    .iter()
                    .map(|e| e.name.as_str())
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            let screen_unchanged = !prev_ocr_sig.is_empty() && ocr_sig == prev_ocr_sig;
            prev_ocr_sig = ocr_sig;

            let prompt_str = build_pc_ocr_step_prompt(&task, &history, &agent_memory, &meta, screen_unchanged, thinking);
            let vis_ms = 0u64;

            let prompt_ids = tok.encode(&prompt_str, false);
            let limit = max_ctx.saturating_sub(256);
            let prompt_slice = if prompt_ids.len() > limit {
                &prompt_ids[prompt_ids.len() - limit..]
            } else {
                &prompt_ids[..]
            };

            eng.vis_overrides.clear();
            // Cache static system prompt prefix so every step reuses it!
            let sys_end_tok = prompt_slice
                .iter()
                .position(|&id| id == tok.im_end_id)
                .map(|i| i + 1)
                .unwrap_or(0);
            let save_sys_at = align_prefix_tokens_4(sys_end_tok);
            let t_pf = Instant::now();
            let (next_tok, _) = eng.prefill_cached_with_prefix_save(prompt_slice, mtp_head.as_deref_mut(), save_sys_at)?;
            let pf_ms = t_pf.elapsed().as_millis() as u64;

            let mut utf8_buf: Vec<u8> = Vec::new();
            let mut raw_out = String::new();
            let mut in_thought = thinking;
            let t_dec = Instant::now();
            let max_gen = 1024usize.min(max_ctx.saturating_sub(prompt_slice.len() + 2));
            let (gen_toks, _) = run_generation_loop(
                eng,
                mtp_head.as_deref_mut(),
                tok,
                next_tok,
                prompt_slice.len(),
                max_gen,
                max_ctx,
                0.20,
                10,
                0.20,
                draft_k,
                if thinking { Some(512) } else { None },
                |tid, _, _| {
                    if tid == tok.think_start_id {
                        in_thought = true;
                        return true;
                    }
                    if tid == tok.think_end_id {
                        in_thought = false;
                        utf8_buf.clear();
                        return true;
                    }
                    utf8_buf.extend_from_slice(&tok.decode_token_bytes(tid));
                    if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                        if !in_thought {
                            raw_out.push_str(s);
                        }
                        utf8_buf.clear();
                    }
                    true
                },
            );
            let dec_ms = t_dec.elapsed().as_millis() as u64;

            let decision = match parse_pc_decision(&raw_out) {
                Ok(d) => d,
                Err(e) => {
                    append_pc_log(&format!(
                        "STEP {} PARSE_ERR {} raw=\"{}\"",
                        step,
                        e,
                        raw_out.chars().take(200).collect::<String>().replace('\n', " ")
                    ));
                    history.push(PcStepHistory {
                        step,
                        active_window: meta.active_window.clone(),
                        thought: format!("JSON parse error: {}", e),
                        action_log: vec!["invalid JSON response".to_string()],
                    });
                    continue;
                }
            };

            if !decision.memory.trim().is_empty() {
                agent_memory = decision.memory.trim().to_string();
            }

            if let Some(ref reason) = decision.pause_for_user {
                if !reason.trim().is_empty() {
                    append_pc_log(&format!("STEP {} PAUSE_FOR_USER reason=\"{}\"", step, reason));
                    let _ = send_sse_event(
                        stream,
                        "pause",
                        &serde_json::json!({
                            "step": step,
                            "reason": reason,
                            "screen_url": live_screen_src,
                        })
                        .to_string(),
                    );
                    return Ok(());
                }
            }

            // 4. Execute batch of actions BEFORE checking decision.done (model often sends write_file + done:true together!)
            let mut act_ms = 0u64;
            let mut act_ok = true;
            let mut act_log: Vec<String> = Vec::new();
            let cur_action_sig = serde_json::to_string(&decision.actions).unwrap_or_default();
            let is_stuck_repeat = screen_unchanged
                && !decision.done
                && !cur_action_sig.is_empty()
                && cur_action_sig == last_action_sig;
            last_action_sig = cur_action_sig;
            if is_stuck_repeat {
                act_ok = false;
                act_log.push("BLOCKED_REPEAT: экран не изменился — НЕ повторяй то же действие, выбери другой ref/id, scroll или open_url!".to_string());
            } else if !decision.actions.is_empty() {
                let t_act = Instant::now();
                let act_json_path = pc_dir.join(format!("act_step_{}.json", step));
                let _ = fs::write(&act_json_path, serde_json::to_string(&decision.actions)?);
                let act_out = std::process::Command::new("python")
                    .env("PYTHONIOENCODING", "utf-8")
                    .args([
                        "tools/pc_use.py",
                        "act",
                        &meta_path.to_string_lossy(),
                        &act_json_path.to_string_lossy(),
                    ])
                    .output();
                act_ms = t_act.elapsed().as_millis() as u64;

                let (ok, logs) = match act_out {
                    Ok(o) => {
                        let txt = String::from_utf8_lossy(&o.stdout).to_string();
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                            if v.get("failsafe").and_then(|x| x.as_bool()).unwrap_or(false) {
                                failsafe_triggered = true;
                            }
                            let ok = v.get("ok").and_then(|x| x.as_bool()).unwrap_or(o.status.success());
                            let logs: Vec<String> = v
                                .get("log")
                                .and_then(|x| x.as_array())
                                .map(|arr| arr.iter().filter_map(|i| i.as_str().map(String::from)).collect())
                                .unwrap_or_default();
                            (ok, logs)
                        } else {
                            (o.status.success(), vec![txt.trim().to_string()])
                        }
                    }
                    Err(e) => (false, vec![format!("act error: {}", e)]),
                };
                act_ok = ok;
                act_log = logs;
            }

            if decision.done {
                final_summary = if decision.summary.trim().is_empty() {
                    decision.thought.clone()
                } else {
                    decision.summary.clone()
                };
                if act_log.is_empty() {
                    act_log.push("Готово".to_string());
                }
                append_pc_log(&format!(
                    "STEP {} DONE cap={}ms vis={}ms pf={}ms dec={}ms({}) act={}ms actions={:?} summary=\"{}\"",
                    step, cap_ms, vis_ms, pf_ms, dec_ms, gen_toks, act_ms, act_log, final_summary
                ));
                let _ = send_sse_event(
                    stream,
                    "step_done",
                    &serde_json::json!({
                        "step": step,
                        "screen_url": live_screen_src,
                        "active_window": meta.active_window,
                        "mode": meta.mode,
                        "intent": decision.intent,
                        "thought": decision.thought,
                        "actions": act_log,
                        "elapsed_ms": t_step.elapsed().as_millis() as u64,
                        "ok": act_ok,
                    })
                    .to_string(),
                );
                break;
            }

            append_pc_log(&format!(
                "STEP {} mode={} cap={}ms vis={}ms pf={}ms dec={}ms({}) act={}ms ok={} failsafe={} actions={:?}",
                step, meta.mode, cap_ms, vis_ms, pf_ms, dec_ms, gen_toks, act_ms, act_ok, failsafe_triggered, act_log
            ));

            history.push(PcStepHistory {
                step,
                active_window: meta.active_window.clone(),
                thought: decision.thought.clone(),
                action_log: act_log.clone(),
            });

            if !send_sse_event(
                stream,
                "step_done",
                &serde_json::json!({
                    "step": step,
                    "screen_url": live_screen_src,
                    "active_window": meta.active_window,
                    "mode": meta.mode,
                    "intent": decision.intent,
                    "thought": decision.thought,
                    "actions": act_log,
                    "elapsed_ms": t_step.elapsed().as_millis() as u64,
                    "ok": act_ok,
                })
                .to_string(),
            ) {
                append_pc_log(&format!("STEP {} ABORTED by client", step));
                return Ok(());
            }

            if failsafe_triggered {
                final_summary = "Аварийный стоп: мышка переведена в угол (0, 0).".to_string();
                break;
            }
        }

        let _ = send_sse_event(
            stream,
            "done",
            &serde_json::json!({
                "summary": if final_summary.is_empty() { "Лимит шагов достигнут.".to_string() } else { final_summary },
                "steps": history.len(),
                "failsafe": failsafe_triggered,
            })
            .to_string(),
        );
        return Ok(());
    }

    send_json(stream, "404 Not Found", r#"{"error":"unknown /api/pc endpoint"}"#)
}

#[cfg(test)]
mod server_guard_tests {
    use super::*;

    #[test]
    fn test_detect_verbatim_repeat_long_block() {
        let block: Vec<i32> = (100..136).collect();
        let mut seq = vec![1, 2, 3, 4, 5];
        seq.extend_from_slice(&block);
        seq.extend_from_slice(&[999, 998]);
        seq.extend_from_slice(&block);
        assert_eq!(detect_verbatim_repeat(&seq, 36), Some(seq.len() - 36));
    }

    #[test]
    fn test_detect_verbatim_repeat_ignores_short_repeats() {
        let mut seq = vec![1, 2, 3, 4, 5];
        seq.extend_from_slice(&[10, 11, 12, 13, 14]);
        seq.extend_from_slice(&[20, 21, 22, 23, 24]);
        seq.extend_from_slice(&[10, 11, 12, 13, 14]);
        assert_eq!(detect_verbatim_repeat(&seq, 36), None);
        assert_eq!(detect_verbatim_repeat(&seq, 0), None);
    }

    #[test]
    fn test_validate_image_magic() {
        assert_eq!(validate_image_magic(&[0xFF, 0xD8, 0xFF, 0xE0]), Some("jpg"));
        assert_eq!(validate_image_magic(&[0x89, 0x50, 0x4E, 0x47, 0x0D]), Some("png"));
        assert_eq!(validate_image_magic(b"RIFF\x00\x00\x00\x00WEBPxxxx"), Some("webp"));
        assert_eq!(validate_image_magic(b"not an image"), None);
    }
}
