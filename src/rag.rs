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
    pub images: Vec<String>,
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
) -> String {
    let mut transcript = String::new();
    for m in msgs_to_archive {
        let role = if m.role == "user" { "USER" } else { "ASSISTANT" };
        let body: String = m.content.chars().take(1800).collect();
        transcript.push_str(&format!("[{}]: {}\n\n", role, body));
    }

    let mut existing_titles = String::new();
    for c in existing_cards.iter().take(24) {
        existing_titles.push_str(&format!("- [{}] {}: {}\n", c.category, c.title, c.content.chars().take(120).collect::<String>()));
    }

    let sys_ctx = if system_prompt.trim().is_empty() {
        "(нет)".to_string()
    } else {
        system_prompt.trim().chars().take(2500).collect()
    };

    format!(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
<|im_start|>user\n\
Ты — модуль памяти и вики чата FQ-CHAT. Твоя задача: сжать архивируемую часть переписки в компактный связный пересказ и обновить/создать атомарные карточки памяти этого чата.\n\
ВАЖНО: Всегда учитывай СИСТЕМНУЮ ИНСТРУКЦИЮ ниже как установленный канон — НИКОГДА не гадай, что происходит, и не пиши мета-догадки.\n\
Ответь СТРОГО валидным JSON без пояснений и без markdown-обёртки, в следующем формате:\n\
{{\n\
  \"recap\": \"Связное резюме контекста (3-6 предложений, ключевые факты, решения, имена, числа, цели, на языке диалога)\",\n\
  \"cards\": [\n\
    {{\n\
      \"category\": \"FACT | DECISION | CODE | PREF | ENTITY\",\n\
      \"title\": \"Короткий точный заголовок (2-5 слов)\",\n\
      \"content\": \"Минимально-достаточная выжимка факта/решения/кода (1-3 предложения)\",\n\
      \"keywords\": [\"ключевое_слово1\", \"ключевое_слово2\", \"ключевое_слово3\"]\n\
    }}\n\
  ]\n\
}}\n\
Правила:\n\
- Создай или обнови 2–6 высокосигнальных карточек (если заголовок совпадает с существующей карточкой — обнови её суть без дубликатов).\n\
- Сохраняй точные числа, имена, пути, названия технологий и предпочтения пользователя.\n\n\
СИСТЕМНАЯ ИНСТРУКЦИЯ:\n{}\n\n\
ПРЕДЫДУЩИЙ ПЕРЕСКАЗ:\n{}\n\n\
СУЩЕСТВУЮЩИЕ КАРТОЧКИ ПАМЯТИ ЧАТА:\n{}\n\n\
СООБЩЕНИЯ ДЛЯ СЖАТИЯ:\n{}\n\
Верни только JSON.<|im_end|>\n<|im_start|>assistant\n<think></think>\n{{",
        sys_ctx,
        if prev_recap.trim().is_empty() { "(нет)" } else { prev_recap.trim() },
        if existing_titles.is_empty() { "(нет)" } else { &existing_titles },
        transcript
    )
}

/// Sleep-Time Consolidation ("Сон") for regular chats: updates `recap_summary` and
/// upserts structured per-chat memory wiki cards WITHOUT archiving active messages.
pub fn build_chat_dream_prompt(
    system_prompt: &str,
    prev_recap: &str,
    existing_cards: &[MemoryCard],
    recent_msgs: &[ChatMsg],
) -> String {
    let mut transcript = String::new();
    for m in recent_msgs {
        let role = if m.role == "user" { "USER" } else { "ASSISTANT" };
        let body: String = m.content.chars().take(1600).collect();
        transcript.push_str(&format!("[{}]: {}\n\n", role, body));
    }

    let mut existing_block = String::new();
    for c in existing_cards.iter().take(28) {
        existing_block.push_str(&format!(
            "- [{}] {}: {} (kw: {})\n",
            c.category,
            c.title,
            c.content.chars().take(180).collect::<String>(),
            c.keywords.join(", ")
        ));
    }

    let sys_ctx = if system_prompt.trim().is_empty() {
        "(нет)".to_string()
    } else {
        system_prompt.trim().chars().take(2000).collect()
    };

    format!(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
<|im_start|>user\n\
Ты — модуль «Сон» (Sleep-Time Consolidation) локальной памяти чата FQ-CHAT.\n\
Перевари последние реплики диалога в актуальный краткий пересказ и обновлённую базу карточек памяти (мини-вики именно этого чата).\n\
Правила:\n\
- Если новый факт уточняет или опровергает существующую карточку — верни карточку с ТЕМ ЖЕ `title` и обновлённым `content` (разрешай противоречия, не плоди дубли).\n\
- Извлекай имена, проекты, решения, предпочтения, технические детали, пути, числа и договорённости (1–5 карточек).\n\
- Не пиши воду и мета-комментарии; язык — как в диалоге.\n\
Ответь СТРОГО валидным JSON без markdown-обёртки:\n\
{{\n\
  \"recap\": \"Актуальная связная выжимка диалога (2-5 предложений)\",\n\
  \"cards\": [\n\
    {{\n\
      \"category\": \"FACT | DECISION | CODE | PREF | ENTITY\",\n\
      \"title\": \"Короткий заголовок (2-5 слов)\",\n\
      \"content\": \"Актуальная скомпилированная истина (1-3 предложения)\",\n\
      \"keywords\": [\"тег1\", \"тег2\", \"тег3\"]\n\
    }}\n\
  ]\n\
}}\n\n\
СИСТЕМНАЯ ИНСТРУКЦИЯ:\n{}\n\n\
ТЕКУЩИЙ ПЕРЕСКАЗ:\n{}\n\n\
ТЕКУЩИЕ КАРТОЧКИ ПАМЯТИ:\n{}\n\n\
ПОСЛЕДНИЕ РЕПЛИКИ:\n{}\n\
Верни только JSON.<|im_end|>\n<|im_start|>assistant\n<think></think>\n{{",
        sys_ctx,
        if prev_recap.trim().is_empty() { "(нет)" } else { prev_recap.trim() },
        if existing_block.is_empty() { "(нет)" } else { &existing_block },
        transcript
    )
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

fn raw_card_to_memory_card(rc: RawCard, ts: u64, idx: usize) -> Option<MemoryCard> {
    if rc.title.trim().is_empty() || rc.content.trim().is_empty() {
        return None;
    }
    let cat = match rc.category.trim().to_uppercase().as_str() {
        "FACT" | "DECISION" | "CODE" | "PREF" | "ENTITY" => rc.category.trim().to_uppercase(),
        _ => "FACT".to_string(),
    };
    Some(MemoryCard {
        id: format!("card-{}-{}", ts, idx),
        category: cat,
        title: rc.title.trim().to_string(),
        content: rc.content.trim().to_string(),
        keywords: rc
            .keywords
            .into_iter()
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
            .collect(),
        pinned: false,
        created_at: ts,
    })
}

fn extract_partial_json_string_field(raw: &str, field_name: &str) -> Option<String> {
    let needle = format!("\"{}\"", field_name);
    let idx = raw.find(&needle)?;
    let rest = raw[idx + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            break;
        }
        if c == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some('/') => out.push('/'),
                Some(other) => out.push(other),
                None => break,
            }
        } else {
            out.push(c);
        }
    }
    let trimmed = out.trim().to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

fn extract_complete_cards_from_partial(raw: &str, ts: u64) -> Vec<MemoryCard> {
    let mut cards = Vec::new();
    let Some(idx) = raw.find("\"cards\"") else {
        return cards;
    };
    let bytes = raw.as_bytes();
    let mut i = idx + 7;
    while i < bytes.len() && bytes[i] != b'[' {
        i += 1;
    }
    if i >= bytes.len() {
        return cards;
    }
    i += 1;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b']' {
            break;
        }
        if bytes[i] == b'{' {
            let obj_start = i;
            let mut depth = 1i32;
            let mut in_str = false;
            let mut esc = false;
            i += 1;
            while i < bytes.len() && depth > 0 {
                let b = bytes[i];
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
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                }
                i += 1;
            }
            if depth == 0 {
                if let Ok(rc) = serde_json::from_str::<RawCard>(&raw[obj_start..i]) {
                    if let Some(mc) = raw_card_to_memory_card(rc, ts, cards.len()) {
                        cards.push(mc);
                    }
                }
            } else {
                break;
            }
        } else {
            i += 1;
        }
    }
    cards
}

pub fn parse_recap_json(raw: &str, fallback_prev: &str) -> (String, Vec<MemoryCard>) {
    let ts = now_unix();
    let json_slice = match (raw.find('{'), raw.rfind('}')) {
        (Some(s), Some(e)) if e > s => &raw[s..=e],
        _ => raw,
    };

    if let Ok(parsed) = serde_json::from_str::<RawRecapOutput>(json_slice) {
        let recap = if parsed.recap.trim().is_empty() {
            fallback_prev.to_string()
        } else {
            parsed.recap.trim().to_string()
        };
        let mut cards = Vec::new();
        for (i, rc) in parsed.cards.into_iter().enumerate() {
            if let Some(mc) = raw_card_to_memory_card(rc, ts, i) {
                cards.push(mc);
            }
        }
        return (recap, cards);
    }

    let recap = extract_partial_json_string_field(raw, "recap")
        .unwrap_or_else(|| fallback_prev.to_string());
    let cards = extract_complete_cards_from_partial(raw, ts);
    (recap, cards)
}

pub fn apply_chat_cards_upsert(
    session: &mut ChatSession,
    new_recap: String,
    parsed_cards: Vec<MemoryCard>,
) -> Vec<MemoryCard> {
    if !new_recap.trim().is_empty() {
        session.recap_summary = new_recap.trim().to_string();
    }
    let mut touched = Vec::new();
    for card in parsed_cards {
        let norm = card.title.trim().to_lowercase();
        if let Some(existing) = session
            .cards
            .iter_mut()
            .find(|ec| ec.title.trim().to_lowercase() == norm)
        {
            existing.category = card.category.clone();
            existing.content = card.content.clone();
            for kw in &card.keywords {
                if !existing.keywords.iter().any(|k| k.eq_ignore_ascii_case(kw)) {
                    existing.keywords.push(kw.clone());
                }
            }
            touched.push(existing.clone());
        } else {
            touched.push(card.clone());
            session.cards.push(card);
        }
    }
    touched
}

pub fn build_memory_system_block(recap: &str, active_cards: &[(MemoryCard, u32)]) -> String {
    if recap.is_empty() && active_cards.is_empty() {
        return String::new();
    }
    let mut s = String::from(
        "[ПАМЯТЬ ЧАТА / LONG-TERM MEMORY (дополнительный контекст — используй совместно с главной системной инструкцией и текущим диалогом, не переопределяя системную инструкцию)]\n",
    );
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

#[cfg(test)]
mod recap_recovery_tests {
    use super::*;

    #[test]
    fn test_valid_full_json() {
        let raw = r#"{"recap": "Обсудили проект FastQwen.", "cards": [{"category": "FACT", "title": "Движок", "content": "Rust + CUDA.", "keywords": ["rust", "cuda"]}]}"#;
        let (recap, cards) = parse_recap_json(raw, "prev");
        assert_eq!(recap, "Обсудили проект FastQwen.");
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].title, "Движок");
    }

    #[test]
    fn test_truncated_json_recovers_clean_recap_and_complete_cards() {
        let raw = r#"{"recap": "Говорили о \"Менталисте\" и Патрике Джейне.", "cards": [{"category": "ENTITY", "title": "Патрик Джейн", "content": "Консультант КБР.", "keywords": ["джейн"]}, {"category": "FACT", "title": "Обрезанная карточка", "content": "Незакончен"#;
        let (recap, cards) = parse_recap_json(raw, "prev");
        assert_eq!(recap, "Говорили о \"Менталисте\" и Патрике Джейне.");
        assert!(!recap.contains('{'));
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].title, "Патрик Джейн");
    }

    #[test]
    fn test_braces_inside_code_card() {
        let raw = r#"{"recap": "Код на Rust.", "cards": [{"category": "CODE", "title": "Main fn", "content": "fn main() { let x = {}; }", "keywords": ["rust"]}, {"category": "FACT", "title": "Cut"#;
        let (recap, cards) = parse_recap_json(raw, "prev");
        assert_eq!(recap, "Код на Rust.");
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].content, "fn main() { let x = {}; }");
    }

    #[test]
    fn test_upsert_merges_by_title() {
        let mut session: ChatSession = serde_json::from_str(
            r#"{"id":"c1","title":"T","created_at":1,"updated_at":1,"cards":[{"id":"old","category":"FACT","title":"Кот","content":"Серый","keywords":["кот"],"pinned":false,"created_at":1}]}"#,
        )
        .unwrap();
        let new_cards = vec![MemoryCard {
            id: "n1".into(),
            category: "ENTITY".into(),
            title: "кот".into(),
            content: "Невская маскарадная, 6 кг".into(),
            keywords: vec!["кот".into(), "пунш".into()],
            pinned: false,
            created_at: 2,
        }];
        let touched = apply_chat_cards_upsert(&mut session, "Новый рекап".into(), new_cards);
        assert_eq!(touched.len(), 1);
        assert_eq!(session.cards.len(), 1);
        assert_eq!(session.cards[0].content, "Невская маскарадная, 6 кг");
        assert_eq!(session.cards[0].keywords.len(), 2);
        assert_eq!(session.recap_summary, "Новый рекап");
    }

    #[test]
    fn test_legacy_session_json_with_removed_translator_fields() {
        let raw = r#"{"id":"c1","title":"Old","created_at":1,"updated_at":1,"translate_mode":true,"messages":[{"id":"m1","role":"assistant","content":"Привет","original_en":"Hello","timestamp":1}]}"#;
        let parsed: ChatSession = serde_json::from_str(raw).expect("legacy json must parse");
        assert_eq!(parsed.messages.len(), 1);
        assert_eq!(parsed.messages[0].content, "Привет");
        assert!(parsed.messages[0].images.is_empty());
    }
}
