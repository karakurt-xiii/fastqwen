use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryCard {
    pub id: String,
    pub category: String, // FACT | DECISION | CODE | PREF | ENTITY
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub pinned: bool,
    pub created_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivatedCard {
    pub id: String,
    pub title: String,
    pub category: String,
    pub match_pct: u32,
    pub pinned: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMsg {
    pub id: String,
    pub role: String, // "user" | "assistant"
    pub content: String,
    #[serde(default)]
    pub reasoning: String,
    #[serde(default)]
    pub archived: bool,
    #[serde(default)]
    pub tok_s: f64,
    #[serde(default)]
    pub gen_tokens: usize,
    #[serde(default)]
    pub think_ms: u64,
    #[serde(default)]
    pub rag_cards: Vec<ActivatedCard>,
    #[serde(default)]
    pub original_en: String,
    pub timestamp: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSession {
    pub id: String,
    pub title: String,
    pub created_at: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub messages: Vec<ChatMsg>,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub recap_summary: String,
    #[serde(default)]
    pub cards: Vec<MemoryCard>,
    #[serde(default = "default_threshold")]
    pub recap_threshold_pct: u32,
    #[serde(default = "default_true")]
    pub auto_recap: bool,
    #[serde(default)]
    pub recap_count: u32,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_k")]
    pub top_k: i32,
    #[serde(default = "default_min_p")]
    pub min_p: f32,
    #[serde(default = "default_effort")]
    pub reasoning_effort: String,
    #[serde(default = "default_web_mode")]
    pub web_mode: String,
    #[serde(default)]
    pub translate_mode: bool,
    #[serde(default)]
    pub world_id: Option<String>,
}

fn default_threshold() -> u32 {
    70
}
fn default_true() -> bool {
    true
}
fn default_temperature() -> f32 {
    0.85
}
fn default_top_k() -> i32 {
    5
}
fn default_min_p() -> f32 {
    0.35
}
fn default_effort() -> String {
    "high".to_string()
}
fn default_web_mode() -> String {
    "fast".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatSummaryItem {
    pub id: String,
    pub title: String,
    pub updated_at: u64,
    pub message_count: usize,
    pub active_message_count: usize,
    pub card_count: usize,
    pub recap_count: u32,
}

pub struct ChatStore {
    dir: PathBuf,
}

impl ChatStore {
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    fn chat_path(&self, id: &str) -> PathBuf {
        let clean: String = id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        self.dir.join(format!("{}.json", clean))
    }

    pub fn list(&self) -> Vec<ChatSummaryItem> {
        let mut items = Vec::new();
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("json") {
                    if let Ok(raw) = fs::read_to_string(&p) {
                        if let Ok(c) = serde_json::from_str::<ChatSession>(&raw) {
                            let active_cnt = c.messages.iter().filter(|m| !m.archived).count();
                            items.push(ChatSummaryItem {
                                id: c.id,
                                title: c.title,
                                updated_at: c.updated_at,
                                message_count: c.messages.len(),
                                active_message_count: active_cnt,
                                card_count: c.cards.len(),
                                recap_count: c.recap_count,
                            });
                        }
                    }
                }
            }
        }
        items.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        items
    }

    pub fn create(&self, title: Option<String>) -> Result<ChatSession> {
        let ts = now_unix();
        let rand_part = (ts.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) >> 32) as u32;
        let id = format!("fq-{}-{:06x}", ts, rand_part & 0xFFFFFF);
        let session = ChatSession {
            id: id.clone(),
            title: title.unwrap_or_else(|| "NEW SESSION".to_string()),
            created_at: ts,
            updated_at: ts,
            messages: Vec::new(),
            system_prompt: String::new(),
            recap_summary: String::new(),
            cards: Vec::new(),
            recap_threshold_pct: 70,
            auto_recap: true,
            recap_count: 0,
            temperature: default_temperature(),
            top_k: default_top_k(),
            min_p: default_min_p(),
            reasoning_effort: default_effort(),
            web_mode: default_web_mode(),
            translate_mode: false,
            world_id: None,
        };
        self.save(&session)?;
        Ok(session)
    }

    pub fn load(&self, id: &str) -> Result<ChatSession> {
        let raw = fs::read_to_string(self.chat_path(id))?;
        let session: ChatSession = serde_json::from_str(&raw)?;
        Ok(session)
    }

    pub fn save(&self, session: &ChatSession) -> Result<()> {
        let data = serde_json::to_string_pretty(session)?;
        fs::write(self.chat_path(&session.id), data)?;
        Ok(())
    }

    pub fn delete(&self, id: &str) -> Result<()> {
        let p = self.chat_path(id);
        if p.exists() {
            fs::remove_file(p)?;
        }
        Ok(())
    }
}

// ============================================================================
// Hybrid BM25 + Russian/English Stemmer Per-Chat RAG Retriever (< 0.5 ms!)
// ============================================================================
fn stem_token(tok: &str) -> String {
    let chars: Vec<char> = tok.chars().collect();
    if chars.len() <= 3 {
        return tok.to_string();
    }
    // Lightweight Russian & English suffix trimming so inflections match cleanly!
    let ru_suffixes = [
        "остью", "ением", "анием", "ями", "ами", "ого", "его", "ому", "ему",
        "ыми", "ими", "ать", "ять", "ить", "еть", "ова", "ева", "ия", "ие",
        "ий", "ый", "ой", "ая", "яя", "ое", "ее", "ые", "ие", "ов", "ев",
        "ей", "ом", "ем", "ам", "ям", "ах", "ях", "ую", "юю", "а", "я", "у", "ю", "е", "и", "ы", "о",
    ];
    let en_suffixes = ["ingly", "tion", "ment", "ness", "ing", "ied", "ies", "ed", "es", "er", "ly", "s"];

    let is_cyr = chars.iter().any(|c| ('\u{0400}'..='\u{04FF}').contains(c));
    if is_cyr {
        for suf in ru_suffixes {
            let slen = suf.chars().count();
            if chars.len() > slen + 2 && tok.ends_with(suf) {
                return chars[..chars.len() - slen].iter().collect();
            }
        }
    } else {
        for suf in en_suffixes {
            if chars.len() > suf.len() + 2 && tok.ends_with(suf) {
                return tok[..tok.len() - suf.len()].to_string();
            }
        }
    }
    tok.to_string()
}

fn tokenize_text(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            if cur.chars().count() >= 2 {
                out.push(stem_token(&cur));
            }
            cur.clear();
        }
    }
    if cur.chars().count() >= 2 {
        out.push(stem_token(&cur));
    }
    out
}

pub fn retrieve_relevant_cards(
    cards: &[MemoryCard],
    query: &str,
    top_k: usize,
) -> Vec<(MemoryCard, u32)> {
    if cards.is_empty() {
        return Vec::new();
    }
    let q_tokens: Vec<String> = tokenize_text(query);
    let q_set: HashSet<&str> = q_tokens.iter().map(|s| s.as_str()).collect();

    // Document frequency across cards for IDF
    let n_docs = cards.len() as f64;
    let mut df: HashMap<String, usize> = HashMap::new();
    let mut card_terms: Vec<(HashMap<String, f64>, f64)> = Vec::with_capacity(cards.len());

    for c in cards {
        let mut tf: HashMap<String, f64> = HashMap::new();
        for t in tokenize_text(&c.title) {
            *tf.entry(t).or_insert(0.0) += 2.5;
        }
        for kw in &c.keywords {
            for t in tokenize_text(kw) {
                *tf.entry(t).or_insert(0.0) += 2.2;
            }
        }
        for t in tokenize_text(&c.content) {
            *tf.entry(t).or_insert(0.0) += 1.0;
        }
        let doc_len: f64 = tf.values().sum::<f64>().max(1.0);
        for k in tf.keys() {
            *df.entry(k.clone()).or_insert(0) += 1;
        }
        card_terms.push((tf, doc_len));
    }

    let avg_dl = card_terms.iter().map(|(_, l)| *l).sum::<f64>() / n_docs.max(1.0);
    let k1 = 1.4;
    let b = 0.65;

    let mut scored: Vec<(usize, f64, bool)> = Vec::new();
    let mut max_raw = 0.0f64;

    for (idx, c) in cards.iter().enumerate() {
        let (ref tf, dl) = card_terms[idx];
        let mut score = 0.0f64;
        for &qt in &q_set {
            // Exact stem match OR prefix match for technical identifiers
            let mut term_tf = tf.get(qt).copied().unwrap_or(0.0);
            if term_tf == 0.0 && qt.chars().count() >= 4 {
                for (dk, &v) in tf {
                    if dk.starts_with(qt) || qt.starts_with(dk.as_str()) {
                        term_tf += v * 0.6;
                    }
                }
            }
            if term_tf > 0.0 {
                let d_freq = df.get(qt).copied().unwrap_or(1) as f64;
                let idf = ((n_docs - d_freq + 0.5) / (d_freq + 0.5) + 1.0).ln().max(0.2);
                score += idf * (term_tf * (k1 + 1.0)) / (term_tf + k1 * (1.0 - b + b * (dl / avg_dl)));
            }
        }
        if score > max_raw {
            max_raw = score;
        }
        if c.pinned || score > 0.25 {
            scored.push((idx, score, c.pinned));
        }
    }

    // Sort: pinned first (or by score), then highest BM25 score
    scored.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut result = Vec::new();
    for (idx, score, pinned) in scored.into_iter().take(top_k) {
        let pct = if pinned && score <= 0.01 {
            100u32
        } else if max_raw > 0.0 {
            ((score / max_raw) * 98.0).clamp(35.0, 99.0) as u32
        } else {
            85u32
        };
        result.push((cards[idx].clone(), pct));
    }
    result
}

// ============================================================================
// Smart Auto-Recap Prompt Builder & Robust JSON Card Extractor
// ============================================================================
pub fn build_recap_extraction_prompt(
    system_prompt: &str,
    prev_recap: &str,
    existing_cards: &[MemoryCard],
    msgs_to_archive: &[&ChatMsg],
    english_mode: bool,
) -> String {
    let mut transcript = String::new();
    for m in msgs_to_archive {
        let role = if m.role == "user" { "USER" } else { "ASSISTANT" };
        let src = if english_mode && !m.original_en.is_empty() {
            m.original_en.as_str()
        } else {
            m.content.as_str()
        };
        let body: String = src.chars().take(1800).collect();
        transcript.push_str(&format!("[{}]: {}\n\n", role, body));
    }

    let mut existing_titles = String::new();
    for c in existing_cards.iter().take(24) {
        existing_titles.push_str(&format!("- [{}] {}\n", c.category, c.title));
    }

    let sys_ctx = if system_prompt.trim().is_empty() {
        "(none)".to_string()
    } else {
        system_prompt.trim().chars().take(2500).collect()
    };

    if english_mode {
        format!(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
<|im_start|>user\n\
You are the memory compressor for FQ-CHAT. Compress the archived transcript into a concise factual recap and atomic RAG memory cards.\n\
CRITICAL: Always respect the SESSION SYSTEM PROMPT / SETTING below as established ground truth — NEVER guess what the scenario is or write meta-commentary like 'the user seems to be playing a game'.\n\
Output STRICT valid JSON only, in clear English, with this exact schema:\n\
{{\n\
  \"recap\": \"Concise factual summary of the conversation/story so far (3-6 sentences, concrete facts, events, names, decisions, numbers)\",\n\
  \"cards\": [\n\
    {{\n\
      \"category\": \"FACT | DECISION | CODE | PREF | ENTITY\",\n\
      \"title\": \"Short title (2-5 words)\",\n\
      \"content\": \"Precise minimal summary (1-3 sentences)\",\n\
      \"keywords\": [\"keyword1\", \"keyword2\", \"keyword3\"]\n\
    }}\n\
  ]\n\
}}\n\
Rules:\n\
- Create 2 to 6 high-signal cards (do not duplicate existing cards, no filler).\n\
- Preserve exact names, numbers, paths, relationships, and user preferences.\n\n\
SESSION SYSTEM PROMPT / SETTING:\n{}\n\n\
PREVIOUS RECAP:\n{}\n\n\
EXISTING CARDS:\n{}\n\n\
MESSAGES TO ARCHIVE:\n{}\n\
Return ONLY JSON.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            sys_ctx,
            if prev_recap.trim().is_empty() { "(empty)" } else { prev_recap.trim() },
            if existing_titles.is_empty() { "(none)" } else { &existing_titles },
            transcript
        )
    } else {
        format!(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
<|im_start|>user\n\
Ты — модуль памяти чата FQ-CHAT. Твоя задача: сжать старую часть переписки в компактный рекап и извлечь атомарные карточки памяти для RAG.\n\
ВАЖНО: Всегда учитывай СИСТЕМНУЮ ИНСТРУКЦИЮ / СЕТТИНГ ниже как установленный канон — НИКОГДА не гадай, что происходит, и не пиши мета-догадки вроде «похоже, это игра».\n\
Ответь СТРОГО валидным JSON без пояснений снаружи, в следующем формате:\n\
{{\n\
  \"recap\": \"Краткое связное резюме всего предыдущего контекста (3-6 предложений, только ключевые факты, решения, имена, числа, цели, язык оригинала)\",\n\
  \"cards\": [\n\
    {{\n\
      \"category\": \"FACT | DECISION | CODE | PREF | ENTITY\",\n\
      \"title\": \"Короткий заголовок (2-5 слов)\",\n\
      \"content\": \"Точная минимально-достаточная выжимка факта/решения/кода (1-3 предложения)\",\n\
      \"keywords\": [\"ключевое_слово1\", \"ключевое_слово2\", \"ключевое_слово3\"]\n\
    }}\n\
  ]\n\
}}\n\
Правила:\n\
- Создай от 2 до 6 карточек только с реально полезной информацией (не дублируй уже существующие карточки, не пиши воду).\n\
- Сохраняй точные числа, имена, пути, названия технологий и предпочтения пользователя.\n\n\
СИСТЕМНАЯ ИНСТРУКЦИЯ / СЕТТИНГ:\n{}\n\n\
ПРЕДЫДУЩИЙ РЕКАП:\n{}\n\n\
УЖЕ СУЩЕСТВУЮЩИЕ КАРТОЧКИ:\n{}\n\n\
СООБЩЕНИЯ ДЛЯ СЖАТИЯ:\n{}\n\
Верни только JSON.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            sys_ctx,
            if prev_recap.is_empty() { "(нет)" } else { prev_recap },
            if existing_titles.is_empty() { "(нет)" } else { &existing_titles },
            transcript
        )
    }
}

#[derive(Deserialize)]
struct RawRecapOutput {
    #[serde(default)]
    recap: String,
    #[serde(default)]
    cards: Vec<RawCard>,
}

#[derive(Deserialize)]
struct RawCard {
    #[serde(default = "default_cat")]
    category: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    keywords: Vec<String>,
}

fn default_cat() -> String {
    "FACT".to_string()
}

pub fn parse_recap_json(raw: &str, fallback_prev: &str) -> (String, Vec<MemoryCard>) {
    // Extract outermost {...} JSON object even if model wrapped in ```json ... ```
    let json_slice = match (raw.find('{'), raw.rfind('}')) {
        (Some(s), Some(e)) if e > s => &raw[s..=e],
        _ => raw,
    };

    if let Ok(parsed) = serde_json::from_str::<RawRecapOutput>(json_slice) {
        let ts = now_unix();
        let recap = if parsed.recap.trim().is_empty() {
            fallback_prev.to_string()
        } else {
            parsed.recap.trim().to_string()
        };
        let mut cards = Vec::new();
        for (i, rc) in parsed.cards.into_iter().enumerate() {
            if rc.title.trim().is_empty() || rc.content.trim().is_empty() {
                continue;
            }
            let cat = match rc.category.trim().to_uppercase().as_str() {
                "FACT" | "DECISION" | "CODE" | "PREF" | "ENTITY" => rc.category.trim().to_uppercase(),
                _ => "FACT".to_string(),
            };
            cards.push(MemoryCard {
                id: format!("card-{}-{}", ts, i),
                category: cat,
                title: rc.title.trim().to_string(),
                content: rc.content.trim().to_string(),
                keywords: rc.keywords,
                pinned: false,
                created_at: ts,
            });
        }
        return (recap, cards);
    }

    // Graceful fallback if JSON was truncated: preserve raw text as recap
    let clean = raw.trim();
    let recap = if clean.is_empty() {
        fallback_prev.to_string()
    } else {
        clean.chars().take(1200).collect()
    };
    (recap, Vec::new())
}

pub fn build_memory_system_block(recap: &str, active_cards: &[(MemoryCard, u32)]) -> String {
    if recap.is_empty() && active_cards.is_empty() {
        return String::new();
    }
    let mut s = String::from("[ПАМЯТЬ ЧАТА / LONG-TERM MEMORY]\n");
    if !recap.is_empty() {
        s.push_str("Краткий рекап предыдущего контекста:\n");
        s.push_str(recap);
        s.push_str("\n\n");
    }
    if !active_cards.is_empty() {
        s.push_str("Релевантные карточки из RAG этого чата:\n");
        for (c, _) in active_cards {
            s.push_str(&format!("- [{}] {}: {}\n", c.category, c.title, c.content));
        }
    }
    s.push_str("[КОНЕЦ ПАМЯТИ]\n");
    s
}
