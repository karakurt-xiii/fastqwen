use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::rag::{now_unix, ChatMsg};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineEvent {
    pub id: String,
    pub event: String,
    #[serde(default)]
    pub witnesses: Vec<String>,
    #[serde(default)]
    pub timestamp: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoreEntry {
    pub id: String,
    pub kind: String,
    pub name: String,
    #[serde(default)]
    pub triggers: Vec<String>,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub compiled_truth: String,
    #[serde(default)]
    pub voice_profile: String,
    #[serde(default)]
    pub timeline: Vec<TimelineEvent>,
    #[serde(default)]
    pub links: Vec<String>,
    #[serde(default)]
    pub updated_at: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SceneHud {
    #[serde(default)]
    pub location: String,
    #[serde(default)]
    pub time: String,
    #[serde(default)]
    pub present_characters: Vec<String>,
    #[serde(default)]
    pub absent_characters: Vec<String>,
    #[serde(default)]
    pub active_hooks: Vec<String>,
    #[serde(default)]
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldState {
    pub id: String,
    pub name: String,
    pub created_at: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub scene: SceneHud,
    #[serde(default)]
    pub entries: Vec<LoreEntry>,
    #[serde(default)]
    pub dream_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSummary {
    pub id: String,
    pub name: String,
    pub entry_count: usize,
    pub dream_count: u32,
    pub updated_at: u64,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const STOPWORDS: &[&str] = &[
    // EN
    "the", "and", "that", "this", "with", "from", "they", "have", "been", "were",
    "what", "when", "where", "which", "about", "into", "your", "their", "there",
    "here", "then", "than", "them", "some", "such", "only", "over", "under",
    "again", "because", "while", "would", "could", "should", "really", "thing",
    "things", "something", "everything", "nothing", "because", "still", "just",
    "like", "know", "want", "need", "make", "made", "very", "much", "many",
    "please", "because", "does", "did", "doing", "done", "came", "come",
    // RU
    "что", "чтобы", "если", "меня", "тебя", "себя", "нее", "нее", "этом",
    "этот", "эта", "эти", "того", "тому", "тоже", "только", "очень", "когда",
    "где", "куда", "почему", "зачем", "какой", "какая", "какие", "будет",
    "было", "будут", "есть", "нет", "как", "так", "вот", "ещё", "еще",
    "просто", "конечно", "наверное", "может", "будешь", "хочу", "хочешь",
    "знаю", "знаешь", "говорю", "говоришь", "делай", "делает", "потом",
    "сейчас", "перед", "после", "между", "вокруг", "через", "без", "для",
    "при", "над", "под", "из", "от", "до", "за", "по", "на", "не", "но",
    "ну", "да", "же", "бы", "был", "была", "были", "весь", "всё", "всех",
    "свой", "своя", "своем", "наш", "наша", "наши", "ваш", "ваша", "твой",
    "твоя", "мой", "моя", "мои", "тут", "там", "тут", "один", "одна",
];

fn is_stopword(tok: &str) -> bool {
    STOPWORDS.contains(&tok)
}

fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= 4)
        .filter(|t| !is_stopword(t))
        .map(|t| t.to_string())
        .collect()
}

fn sanitize_id(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let cleaned = cleaned.trim_matches('_').to_string();
    if cleaned.is_empty() {
        format!("world-{}", now_unix())
    } else {
        cleaned
    }
}

fn slug_id(name: &str, ts: u64) -> String {
    let base = sanitize_id(name);
    format!("{}-{}", base, ts)
}

fn push_unique(list: &mut Vec<String>, value: &str) {
    let v = value.trim();
    if v.is_empty() {
        return;
    }
    let exists = list
        .iter()
        .any(|x| x.eq_ignore_ascii_case(v));
    if !exists {
        list.push(v.to_string());
    }
}

fn clip(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    let head: String = text.chars().take(limit.saturating_sub(1)).collect();
    format!("{}…", head)
}

// ---------------------------------------------------------------------------
// Wikilinks
// ---------------------------------------------------------------------------

pub struct WorldStore {
    dir: PathBuf,
}

impl WorldStore {
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    fn world_path(&self, id: &str) -> PathBuf {
        let clean: String = id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        let safe = if clean.is_empty() { "world".to_string() } else { clean };
        self.dir.join(format!("{}.json", safe))
    }

    pub fn list(&self) -> Vec<WorldSummary> {
        let mut items = Vec::new();
        if let Ok(rd) = fs::read_dir(&self.dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("json") {
                    if let Ok(raw) = fs::read_to_string(&p) {
                        if let Ok(w) = serde_json::from_str::<WorldState>(&raw) {
                            items.push(WorldSummary {
                                id: w.id,
                                name: w.name,
                                entry_count: w.entries.len(),
                                dream_count: w.dream_count,
                                updated_at: w.updated_at,
                            });
                        }
                    }
                }
            }
        }
        items.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        items
    }

    pub fn create(&self, id_opt: Option<String>, name_opt: Option<String>) -> Result<WorldState> {
        let ts = now_unix();
        let rand_part = (ts.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) >> 32) as u32;
        let id = id_opt
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("world-{}-{:06x}", ts, rand_part & 0xFFFFFF));
        let name = name_opt
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "Новый мир".to_string());
        let w = WorldState {
            id,
            name,
            created_at: ts,
            updated_at: ts,
            scene: SceneHud::default(),
            entries: Vec::new(),
            dream_count: 0,
        };
        self.save(&w)?;
        Ok(w)
    }

    pub fn load(&self, id: &str) -> Result<WorldState> {
        let path = self.world_path(id);
        let raw = fs::read_to_string(&path).with_context(|| format!("Failed to read world {}", path.display()))?;
        serde_json::from_str(&raw).context("Failed to parse world JSON")
    }

    pub fn load_or_create(&self, id: &str, default_name: &str) -> Result<WorldState> {
        if let Ok(w) = self.load(id) {
            return Ok(w);
        }
        self.create(Some(id.to_string()), Some(default_name.to_string()))
    }

    pub fn save(&self, world: &WorldState) -> Result<()> {
        let path = self.world_path(&world.id);
        let tmp = path.with_extension("json.tmp");
        let data = serde_json::to_string_pretty(world)?;
        fs::write(&tmp, data)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }

    pub fn delete(&self, id: &str) -> Result<()> {
        let path = self.world_path(id);
        if path.exists() {
            fs::remove_file(path)?;
        }
        Ok(())
    }
}

pub fn extract_wikilinks(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i + 1 < len {
        if bytes[i] == b'[' && bytes[i + 1] == b'[' {
            if let Some(rel) = text[i + 2..].find("]]") {
                let inner = &text[i + 2..i + 2 + rel];
                let target = inner.split('|').next().unwrap_or(inner).trim();
                if !target.is_empty() {
                    push_unique(&mut out, target);
                }
                i += 2 + rel + 2;
                continue;
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Living Lorebook retrieval (pinned -> triggers -> 1-hop graph)
// ---------------------------------------------------------------------------

pub fn retrieve_lore_entries<'a>(
    world: &'a WorldState,
    query: &str,
    max_entries: usize,
) -> Vec<(&'a LoreEntry, bool)> {
    let mut out: Vec<(&'a LoreEntry, bool)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    if max_entries == 0 {
        return out;
    }

    let q_lower = query.to_lowercase();
    let q_tokens: HashSet<String> = tokenize(query).into_iter().collect();

    let by_name: HashMap<String, usize> = world
        .entries
        .iter()
        .enumerate()
        .map(|(i, e)| (e.name.trim().to_lowercase(), i))
        .filter(|(k, _)| !k.is_empty())
        .collect();

    // 1. Pinned entries always come first.
    for entry in &world.entries {
        if entry.pinned {
            if seen.insert(entry.id.clone()) {
                out.push((entry, false));
            }
        }
    }

    // 2. Direct trigger / name matches.
    let mut direct: Vec<usize> = Vec::new();
    for (i, entry) in world.entries.iter().enumerate() {
        if entry.pinned {
            continue;
        }
        let mut hit = false;
        for trigger in &entry.triggers {
            let t = trigger.trim().to_lowercase();
            if t.len() >= 3 && q_lower.contains(&t) {
                hit = true;
                break;
            }
        }
        if !hit {
            let name = entry.name.trim().to_lowercase();
            if !name.is_empty() && q_lower.contains(&name) {
                hit = true;
            }
            if !hit {
                for tok in tokenize(&entry.name) {
                    if q_tokens.contains(&tok) {
                        hit = true;
                        break;
                    }
                }
            }
        }
        if hit {
            direct.push(i);
            if seen.insert(entry.id.clone()) {
                out.push((entry, false));
            }
        }
    }

    // 3. One hop through the [[wikilink]] graph.
    let frontier: Vec<usize> = direct.clone();
    let mut visited: HashSet<usize> = frontier.iter().copied().collect();
    for &idx in &frontier {
        let mut all_links: Vec<String> = world.entries[idx].links.clone();
        for l in extract_wikilinks(&world.entries[idx].compiled_truth) {
            all_links.push(l);
        }
        for link in &all_links {
            let key = link.trim().to_lowercase();
            if let Some(&target) = by_name.get(&key) {
                if visited.insert(target) {
                    if seen.insert(world.entries[target].id.clone()) {
                        out.push((&world.entries[target], true));
                    }
                }
            }
        }
    }

    out.truncate(max_entries);
    out
}

// ---------------------------------------------------------------------------
// MemPalace verbatim archive (BM25)
// ---------------------------------------------------------------------------

pub fn search_verbatim_archive(
    messages: &[ChatMsg],
    query: &str,
    max_hits: usize,
) -> Vec<(usize, String, String)> {
    if max_hits == 0 {
        return Vec::new();
    }

    let mut docs: Vec<(usize, String, Vec<String>)> = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        if !m.archived {
            continue;
        }
        let toks = tokenize(&m.content);
        if toks.is_empty() {
            continue;
        }
        docs.push((i, m.role.clone(), toks));
    }
    if docs.is_empty() {
        return Vec::new();
    }

    let n_docs = docs.len() as f64;
    let avg_len = docs.iter().map(|d| d.2.len() as f64).sum::<f64>() / n_docs;
    let avg_len = if avg_len <= 0.0 { 1.0 } else { avg_len };

    let mut df: HashMap<String, usize> = HashMap::new();
    for d in &docs {
        let mut local: HashSet<String> = HashSet::new();
        for t in &d.2 {
            local.insert(t.clone());
        }
        for t in local {
            *df.entry(t).or_insert(0) += 1;
        }
    }

    let q_tokens = tokenize(query);
    let k1 = 1.5_f64;
    let b = 0.75_f64;

    let mut scored: Vec<(f64, usize, String, String)> = Vec::new();
    for (idx, role, toks) in &docs {
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for t in toks {
            *tf.entry(t.as_str()).or_insert(0) += 1;
        }
        let mut score = 0.0_f64;
        for qt in &q_tokens {
            let n = df.get(qt).copied().unwrap_or(0);
            if n == 0 {
                continue;
            }
            let idf = ((n_docs - n as f64 + 0.5) / (n as f64 + 0.5) + 1.0).ln();
            let f = tf.get(qt.as_str()).copied().unwrap_or(0) as f64;
            if f <= 0.0 {
                continue;
            }
            let len = toks.len() as f64;
            let denom = f + k1 * (1.0 - b + b * (len / avg_len));
            score += idf * (f * (k1 + 1.0)) / denom;
        }
        if score > 0.0 {
            scored.push((score, *idx, role.clone(), toks.join(" ")));
        }
    }

    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });

    let mut out: Vec<(usize, String, String)> = Vec::new();
    for (_, idx, role, _) in scored.into_iter().take(max_hits) {
        let msg = &messages[idx];
        let snippet = clip(msg.content.trim(), 420);
        out.push((idx, role.clone(), snippet));
    }
    out
}

// ---------------------------------------------------------------------------
// System block assembly
// ---------------------------------------------------------------------------

pub fn build_world_system_block(
    world: &WorldState,
    messages: &[ChatMsg],
    recent_query: &str,
    max_entries: usize,
) -> String {
    let query = if recent_query.trim().is_empty() {
        messages
            .iter()
            .rev()
            .find(|m| m.role.eq_ignore_ascii_case("user"))
            .map(|m| m.content.clone())
            .unwrap_or_default()
    } else {
        recent_query.to_string()
    };

    let mut block = String::new();
    block.push_str(&format!(
        "[WORLD SCENE HUD]\nworld: {} ({})\n",
        world.name, world.id
    ));
    block.push_str(&format!(
        "location: {}\ntime: {}\n",
        if world.scene.location.trim().is_empty() {
            "unknown".to_string()
        } else {
            world.scene.location.clone()
        },
        if world.scene.time.trim().is_empty() {
            "unknown".to_string()
        } else {
            world.scene.time.clone()
        }
    ));
    block.push_str(&format!(
        "present: {}\nabsent: {}\nactive_hooks: {}\n",
        if world.scene.present_characters.is_empty() {
            "-".to_string()
        } else {
            world.scene.present_characters.join(", ")
        },
        if world.scene.absent_characters.is_empty() {
            "-".to_string()
        } else {
            world.scene.absent_characters.join(", ")
        },
        if world.scene.active_hooks.is_empty() {
            "-".to_string()
        } else {
            world.scene.active_hooks.join(", ")
        }
    ));
    if !world.scene.notes.trim().is_empty() {
        block.push_str(&format!("notes: {}\n", world.scene.notes.trim()));
    }

    block.push_str("\n[LIVING LOREBOOK & FOG OF WAR]\n");
    let entries = retrieve_lore_entries(world, &query, max_entries);
    if entries.is_empty() {
        block.push_str("(no relevant lore yet — fog of war is thick)\n");
    } else {
        for (entry, via_link) in &entries {
            block.push_str(&format!(
                "- {} [{}]{}\n",
                entry.name,
                if entry.kind.trim().is_empty() {
                    "lore".to_string()
                } else {
                    entry.kind.clone()
                },
                if *via_link { " (via_link)" } else { "" }
            ));
            if !entry.compiled_truth.trim().is_empty() {
                block.push_str(&format!(
                    "  truth: {}\n",
                    clip(entry.compiled_truth.trim(), 320)
                ));
            }
            if !entry.voice_profile.trim().is_empty() {
                block.push_str(&format!(
                    "  voice: {}\n",
                    clip(entry.voice_profile.trim(), 180)
                ));
            }
            if !entry.timeline.is_empty() {
                let tail: Vec<String> = entry
                    .timeline
                    .iter()
                    .rev()
                    .take(3)
                    .map(|ev| {
                        format!(
                            "{}{}",
                            clip(ev.event.trim(), 160),
                            if ev.witnesses.is_empty() {
                                String::new()
                            } else {
                                format!(" [witnesses: {}]", ev.witnesses.join(", "))
                            }
                        )
                    })
                    .collect();
                block.push_str(&format!("  timeline: {}\n", tail.join(" | ")));
            }
            if !entry.links.is_empty() {
                block.push_str(&format!("  links: {}\n", entry.links.join(", ")));
            }
        }
    }

    block.push_str("\n[VERBATIM MEMORY ARCHIVE]\n");
    let hits = search_verbatim_archive(messages, &query, 3);
    if hits.is_empty() {
        block.push_str("(no archived verbatim hits)\n");
    } else {
        for (idx, role, snippet) in &hits {
            block.push_str(&format!("#{} {}> {}\n", idx, role, snippet));
        }
    }

    clip(&block, 7000)
}

// ---------------------------------------------------------------------------
// Dreaming
// ---------------------------------------------------------------------------

pub fn build_dreaming_prompt(
    world: &WorldState,
    system_prompt: &str,
    recent_messages: &[ChatMsg],
    english_mode: bool,
) -> String {
    let mut p = String::new();
    p.push_str("=== DREAMING PASS (offline consolidation) ===\n\n");
    p.push_str("--- FULL SYSTEM PROMPT ---\n");
    p.push_str(system_prompt);
    p.push_str("\n--- END SYSTEM PROMPT ---\n\n");
    p.push_str("--- CURRENT WORLD STATE ---\n");
    p.push_str(&serde_json::to_string_pretty(world).unwrap_or_default());
    p.push_str("\n--- END WORLD STATE ---\n\n");
    p.push_str("--- RECENT TURNS ---\n");
    for m in recent_messages {
        let body = if english_mode && !m.original_en.is_empty() {
            m.original_en.clone()
        } else {
            m.content.clone()
        };
        p.push_str(&format!("{}: {}\n", m.role, body.trim()));
    }
    p.push_str("--- END RECENT TURNS ---\n\n");

    if english_mode {
        p.push_str(
            "Consolidate the recent turns into the world. Update the scene HUD and the living \
             lorebook. Use [[wikilinks]] inside compiled_truth to connect entities.\n\n",
        );
        p.push_str("Reply with STRICT JSON only, no prose, no code fences:\n");
        p.push_str(
            "{\n  \"scene\": {\n    \"location\": \"...\",\n    \"time\": \"...\",\n    \
             \"present_characters\": [\"...\"],\n    \"absent_characters\": [\"...\"],\n    \
             \"active_hooks\": [\"...\"],\n    \"notes\": \"...\"\n  },\n  \"upsert_entries\": [\n    {\n      \
             \"name\": \"...\",\n      \"kind\": \"character|location|faction|item|event|rule\",\n      \
             \"triggers\": [\"...\"],\n      \"compiled_truth\": \"...\",\n      \"voice_profile\": \"(for CHARACTER: speech cadence, jargon/profanity/formality, physical habit while speaking)\",\n      \"new_events\": [\n        \
             { \"event\": \"...\", \"witnesses\": [\"...\"] }\n      ]\n    }\n  ]\n}\n",
        );
    } else {
        p.push_str(
            "Сконсолидируй последние реплики в мир. Обнови HUD сцены и живой лорбук. \
             Используй [[wikilinks]] внутри compiled_truth для связей между сущностями.\n\n",
        );
        p.push_str("Ответь СТРОГИМ JSON только, без прозы и без code fences:\n");
        p.push_str(
            "{\n  \"scene\": {\n    \"location\": \"...\",\n    \"time\": \"...\",\n    \
             \"present_characters\": [\"...\"],\n    \"absent_characters\": [\"...\"],\n    \
             \"active_hooks\": [\"...\"],\n    \"notes\": \"...\"\n  },\n  \"upsert_entries\": [\n    {\n      \
             \"name\": \"...\",\n      \"kind\": \"CHARACTER|LOCATION|FACTION|ITEM|LORE\",\n      \
             \"triggers\": [\"...\"],\n      \"compiled_truth\": \"...\",\n      \"voice_profile\": \"(для CHARACTER: темп речи, мат/жаргон/сухость, привычка рук/взгляда)\",\n      \"new_events\": [\n        \
             { \"event\": \"...\", \"witnesses\": [\"...\"] }\n      ]\n    }\n  ]\n}\n",
        );
    }
    p
}

/// Fast delta-only Micro-Dream prompt run right after each RP turn (~3-5s):
/// updates ONLY what changed in the last exchange (Scene HUD, who entered/left,
/// who witnessed/learned what for Fog of War, and voice_profile of newly introduced characters).
pub fn build_micro_dream_prompt(
    world: &WorldState,
    system_prompt: &str,
    last_exchange: &[ChatMsg],
    english_mode: bool,
) -> String {
    let mut p = String::new();
    p.push_str("=== MICRO-DREAM (fast 1-turn delta update) ===\n");
    if !system_prompt.trim().is_empty() {
        p.push_str("SETTING: ");
        p.push_str(&clip(system_prompt.trim(), 900));
        p.push_str("\n\n");
    }
    p.push_str("CURRENT SCENE HUD:\n");
    p.push_str(&serde_json::to_string(&world.scene).unwrap_or_default());
    p.push_str("\nKNOWN ENTITIES: ");
    let names: Vec<&str> = world.entries.iter().map(|e| e.name.as_str()).collect();
    p.push_str(&if names.is_empty() { "(none)".to_string() } else { names.join(", ") });
    p.push_str("\n\nLAST TURN:\n");
    for m in last_exchange {
        let body = if english_mode && !m.original_en.is_empty() {
            m.original_en.as_str()
        } else {
            m.content.as_str()
        };
        p.push_str(&format!("{}: {}\n", m.role, clip(body.trim(), 1400)));
    }
    p.push_str(
        "\nReturn ONLY a tiny, strict JSON delta (no prose, no fences). Keep every string ultra-brief (<= 15 words) so the entire JSON fits under 300 tokens. \
Include ONLY changed scene fields and ONLY characters/locations/items that changed or newly appeared in LAST TURN (1 to 3 entries max). \
Always record `witnesses` accurately for Fog of War (ONLY characters physically present in the room saw/heard the event), and capture `voice_profile` for any newly introduced character.\n\
Schema:\n\
{\"scene\":{\"location\":\"...\",\"time\":\"...\",\"present_characters\":[...],\"absent_characters\":[...],\"active_hooks\":[...],\"notes\":\"...\"},\"upsert_entries\":[{\"name\":\"...\",\"kind\":\"CHARACTER|LOCATION|ITEM|LORE|FACTION\",\"triggers\":[...],\"compiled_truth\":\"...\",\"voice_profile\":\"...\",\"new_events\":[{\"event\":\"...\",\"witnesses\":[...]}]}]}\n",
    );
    p
}

pub fn apply_dreaming_json(world: &mut WorldState, raw_output: &str) -> Result<(usize, usize)> {
    let start = raw_output
        .find('{')
        .context("dreaming output contains no JSON object")?;
    let end = raw_output.rfind('}').context("dreaming output has no closing brace")?;
    if end <= start {
        anyhow::bail!("dreaming output JSON object is malformed");
    }
    let slice = &raw_output[start..=end];
    let value: serde_json::Value =
        serde_json::from_str(slice).context("failed to parse dreaming JSON")?;

    let now = now_unix();
    let mut entries_updated = 0usize;
    let mut events_added = 0usize;

    // --- Scene HUD ---
    if let Some(scene) = value.get("scene").filter(|v| v.is_object()) {
        for field in ["location", "time", "notes"] {
            if let Some(s) = scene.get(field).and_then(|v| v.as_str()) {
                if !s.trim().is_empty() {
                    match field {
                        "location" => world.scene.location = s.trim().to_string(),
                        "time" => world.scene.time = s.trim().to_string(),
                        "notes" => world.scene.notes = s.trim().to_string(),
                        _ => {}
                    }
                }
            }
        }
        for field in ["present_characters", "absent_characters", "active_hooks"] {
            if let Some(arr) = scene.get(field).and_then(|v| v.as_array()) {
                let mut collected: Vec<String> = Vec::new();
                for item in arr {
                    if let Some(s) = item.as_str() {
                        push_unique(&mut collected, s);
                    }
                }
                if !collected.is_empty() {
                    match field {
                        "present_characters" => world.scene.present_characters = collected,
                        "absent_characters" => world.scene.absent_characters = collected,
                        _ => world.scene.active_hooks = collected,
                    }
                }
            }
        }
    }

    // --- Lorebook upserts ---
    if let Some(list) = value.get("upsert_entries").and_then(|v| v.as_array()) {
        for item in list {
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if name.is_empty() {
                continue;
            }
            let kind = item
                .get("kind")
                .and_then(|v| v.as_str())
                .unwrap_or("lore")
                .trim()
                .to_string();
            let mut triggers: Vec<String> = Vec::new();
            if let Some(arr) = item.get("triggers").and_then(|v| v.as_array()) {
                for t in arr {
                    if let Some(s) = t.as_str() {
                        push_unique(&mut triggers, s);
                    }
                }
            }
            let compiled_truth = item
                .get("compiled_truth")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let voice_profile = item
                .get("voice_profile")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();

            let mut new_events: Vec<TimelineEvent> = Vec::new();
            if let Some(arr) = item.get("new_events").and_then(|v| v.as_array()) {
                for ev in arr {
                    let text = ev
                        .get("event")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    if text.is_empty() {
                        continue;
                    }
                    let mut witnesses: Vec<String> = Vec::new();
                    if let Some(w) = ev.get("witnesses").and_then(|v| v.as_array()) {
                        for x in w {
                            if let Some(s) = x.as_str() {
                                push_unique(&mut witnesses, s);
                            }
                        }
                    }
                    new_events.push(TimelineEvent {
                        id: slug_id(&name, now + new_events.len() as u64),
                        event: text,
                        witnesses,
                        timestamp: now,
                    });
                }
            }

            let idx = world
                .entries
                .iter()
                .position(|e| e.name.trim().eq_ignore_ascii_case(&name));

            match idx {
                Some(i) => {
                    let entry = &mut world.entries[i];
                    for t in &triggers {
                        push_unique(&mut entry.triggers, t);
                    }
                    if !compiled_truth.is_empty() {
                        entry.compiled_truth = compiled_truth.clone();
                    }
                    if !voice_profile.is_empty() {
                        entry.voice_profile = voice_profile.clone();
                    }
                    for ev in new_events {
                        entry.timeline.push(ev);
                        events_added += 1;
                    }
                    entry.updated_at = now;
                }
                None => {
                    let mut timeline: Vec<TimelineEvent> = Vec::new();
                    for ev in new_events {
                        timeline.push(ev);
                        events_added += 1;
                    }
                    world.entries.push(LoreEntry {
                        id: slug_id(&name, now),
                        kind: if kind.is_empty() {
                            "LORE".to_string()
                        } else {
                            kind.to_uppercase()
                        },
                        name: name.clone(),
                        triggers,
                        pinned: false,
                        compiled_truth,
                        voice_profile,
                        timeline,
                        links: Vec::new(),
                        updated_at: now,
                    });
                }
            }
            entries_updated += 1;
        }
    }

    // --- Refresh wikilinks on all entries ---
    for entry in &mut world.entries {
        let mut link_src = entry.compiled_truth.clone();
        for ev in &entry.timeline {
            link_src.push('\n');
            link_src.push_str(&ev.event);
        }
        entry.links = extract_wikilinks(&link_src);
    }

    world.dream_count = world.dream_count.saturating_add(1);
    world.updated_at = now;
    Ok((entries_updated, events_added))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_msg(role: &str, content: &str, archived: bool) -> ChatMsg {
        ChatMsg {
            id: "m".to_string(),
            role: role.to_string(),
            content: content.to_string(),
            reasoning: String::new(),
            archived,
            tok_s: 0.0,
            gen_tokens: 0,
            think_ms: 0,
            rag_cards: Vec::new(),
            original_en: String::new(),
            timestamp: 0,
        }
    }

    #[test]
    fn test_extract_wikilinks_dedup() {
        let links = extract_wikilinks("Met [[Victor]] at [[Red Tavern]] with [[victor]] and [[Silver Key]].");
        assert_eq!(links.len(), 3);
        assert!(links.iter().any(|l| l.eq_ignore_ascii_case("Victor")));
        assert!(links.iter().any(|l| l.eq_ignore_ascii_case("Red Tavern")));
        assert!(links.iter().any(|l| l.eq_ignore_ascii_case("Silver Key")));
    }

    #[test]
    fn test_retrieve_lore_pinned_trigger_and_1hop_wikilink() {
        let mut w = WorldState {
            id: "w1".into(),
            name: "Noir".into(),
            created_at: 0,
            updated_at: 0,
            scene: SceneHud::default(),
            entries: vec![
                LoreEntry {
                    id: "e1".into(),
                    kind: "CHARACTER".into(),
                    name: "Victor".into(),
                    triggers: vec!["виктор".into(), "detective".into()],
                    pinned: false,
                    compiled_truth: "Hiding at [[Red Tavern]] with an injured shoulder.".into(),
                    voice_profile: "clipped, dry noir cadence".into(),
                    timeline: vec![],
                    links: vec!["Red Tavern".into()],
                    updated_at: 0,
                },
                LoreEntry {
                    id: "e2".into(),
                    kind: "LOCATION".into(),
                    name: "Red Tavern".into(),
                    triggers: vec!["таверна".into()],
                    pinned: false,
                    compiled_truth: "Burned down on the docks.".into(),
                    voice_profile: String::new(),
                    timeline: vec![],
                    links: vec![],
                    updated_at: 0,
                },
                LoreEntry {
                    id: "e3".into(),
                    kind: "LORE".into(),
                    name: "City Curfew".into(),
                    triggers: vec![],
                    pinned: true,
                    compiled_truth: "No one leaves after midnight.".into(),
                    voice_profile: String::new(),
                    timeline: vec![],
                    links: vec![],
                    updated_at: 0,
                },
            ],
            dream_count: 0,
        };
        let hits = retrieve_lore_entries(&w, "Where is the detective?", 6);
        let names: Vec<&str> = hits.iter().map(|(e, _)| e.name.as_str()).collect();
        assert!(names.contains(&"City Curfew"), "pinned missing: {:?}", names);
        assert!(names.contains(&"Victor"), "trigger missing: {:?}", names);
        assert!(names.contains(&"Red Tavern"), "1-hop wikilink missing: {:?}", names);
        w.entries.clear();
    }

    #[test]
    fn test_search_verbatim_archive() {
        let msgs = vec![
            mk_msg("user", "He promised to bring the cobalt dagger before dawn.", true),
            mk_msg("assistant", "We drank tea in silence.", true),
            mk_msg("user", "Active unarchived cobalt dagger mention.", false),
        ];
        let hits = search_verbatim_archive(&msgs, "What about the cobalt dagger?", 2);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, 0);
        assert!(hits[0].2.contains("cobalt dagger"));
    }

    #[test]
    fn test_apply_dreaming_json() {
        let mut w = WorldState {
            id: "w2".into(),
            name: "Test".into(),
            created_at: 0,
            updated_at: 0,
            scene: SceneHud::default(),
            entries: vec![],
            dream_count: 0,
        };
        let raw = "```json\n{\"scene\":{\"location\":\"Harbor\",\"time\":\"Midnight\",\"present_characters\":[\"Mara\"],\"absent_characters\":[\"Victor\"],\"active_hooks\":[\"Find ledger\"],\"notes\":\"Rain\"},\"upsert_entries\":[{\"name\":\"Mara\",\"kind\":\"CHARACTER\",\"triggers\":[\"mara\"],\"compiled_truth\":\"Guards the [[Harbor]] gate.\",\"new_events\":[{\"event\":\"Stole the ledger\",\"witnesses\":[\"Mara\"]}]}]}\n```";
        let (up, evs) = apply_dreaming_json(&mut w, raw).expect("dreaming json");
        assert_eq!(up, 1);
        assert_eq!(evs, 1);
        assert_eq!(w.scene.location, "Harbor");
        assert_eq!(w.entries.len(), 1);
        assert_eq!(w.entries[0].links, vec!["Harbor".to_string()]);
        assert_eq!(w.entries[0].timeline[0].witnesses, vec!["Mara".to_string()]);
        assert_eq!(w.dream_count, 1);
    }
}

