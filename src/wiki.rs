use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

const INDEX_FILE: &str = "index.md";
const LOG_FILE: &str = "log.md";
const SUMMARY_MAX: usize = 140;
const BLOCK_MAX: usize = 6000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WikiPageSummary {
    pub slug: String,
    #[serde(default)]
    pub folder: String,
    pub title: String,
    pub summary: String,
    pub updated_at: u64,
    pub bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WikiPage {
    pub slug: String,
    #[serde(default)]
    pub folder: String,
    pub title: String,
    pub content: String,
    pub updated_at: u64,
}

#[derive(Debug, Clone)]
pub struct WikiStore {
    dir: PathBuf,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn title_of(content: &str, slug: &str) -> String {
    for line in content.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("# ") {
            let title = rest.trim();
            if !title.is_empty() {
                return title.to_string();
            }
        }
    }
    slug.to_string()
}

fn summary_of(content: &str) -> String {
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let mut out: String = t.chars().take(SUMMARY_MAX).collect();
        if t.chars().count() > SUMMARY_MAX {
            out.push_str("...");
        }
        return out;
    }
    String::new()
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "что" | "как" | "это" | "его" | "ему" | "её" | "ее" | "они" | "она" | "оно" | "для" | "при"
            | "про" | "без" | "над" | "под" | "или" | "если" | "чтобы" | "чтоб" | "когда" | "тогда"
            | "потом" | "потому" | "очень" | "просто" | "только" | "даже" | "все" | "всё" | "всех"
            | "всего" | "этого" | "этом" | "этой" | "эту" | "эти" | "так" | "там" | "тут" | "здесь"
            | "уже" | "еще" | "ещё" | "раз" | "два" | "три" | "был" | "была" | "было" | "были"
            | "быть" | "будет" | "есть" | "нет" | "них" | "ним" | "ней" | "нам" | "вам" | "вас"
            | "нас" | "мне" | "меня" | "тебе" | "тебя" | "себя" | "себе" | "свой" | "свою" | "свои"
            | "который" | "которая" | "которое" | "которые" | "может" | "можно" | "надо" | "нужно"
            | "после" | "перед" | "через" | "между" | "теперь" | "сейчас" | "всегда" | "никогда"
            | "такой" | "такая" | "такое" | "такие" | "расскажи" | "объясни" | "скажи" | "знаешь"
            | "помнишь" | "помоги" | "напиши" | "сделай" | "давай" | "хочу" | "нужен" | "нужна"
            | "подскажи" | "какой" | "какая" | "какое" | "какие" | "почему" | "зачем" | "откуда"
            | "the" | "and" | "for" | "that" | "this" | "with" | "from" | "are" | "was" | "were"
            | "have" | "has" | "had" | "not" | "but" | "you" | "your" | "about" | "into" | "just"
            | "like" | "what" | "when" | "where" | "which" | "who" | "how" | "why" | "can" | "will"
            | "tell" | "explain" | "please" | "show" | "give" | "know"
    )
}

fn extract_heading_and_bold_tokens(content: &str) -> Vec<String> {
    let mut raw = String::new();
    for line in content.lines() {
        let t = line.trim();
        if t.starts_with('#') {
            raw.push_str(t.trim_start_matches('#'));
            raw.push(' ');
        }
        let mut rest = t;
        while let Some(s) = rest.find("**") {
            let after = &rest[s + 2..];
            if let Some(e) = after.find("**") {
                raw.push_str(&after[..e]);
                raw.push(' ');
                rest = &after[e + 2..];
            } else {
                break;
            }
        }
    }
    tokenize(&raw)
}

fn tokenize(text: &str) -> Vec<String> {
    text.chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .to_lowercase()
        .split_whitespace()
        .filter(|t| t.chars().count() >= 4 && !is_stopword(t))
        .map(|t| t.to_string())
        .collect()
}

fn token_matches(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let ac = a.chars().count();
    let bc = b.chars().count();
    if ac >= 4 && bc >= 4 {
        let min_stem = ac.min(bc).min(5);
        let sa: String = a.chars().take(min_stem).collect();
        let sb: String = b.chars().take(min_stem).collect();
        return sa == sb;
    }
    false
}

impl WikiStore {
    fn sanitize_segment(raw: &str) -> String {
        let mut out = String::with_capacity(raw.len());
        let mut prev_hyphen = false;
        for ch in raw.chars() {
            for c in ch.to_lowercase() {
                if c.is_alphanumeric() || c == '_' {
                    out.push(c);
                    prev_hyphen = false;
                } else if c == '-' || c == ' ' {
                    if !prev_hyphen {
                        out.push('-');
                        prev_hyphen = true;
                    }
                }
            }
        }
        out.trim_matches('-').to_string()
    }

    pub fn sanitize_slug(raw: &str) -> String {
        let parts: Vec<String> = raw
            .replace('\\', "/")
            .split('/')
            .map(Self::sanitize_segment)
            .filter(|s| !s.is_empty() && s != "." && s != "..")
            .take(2)
            .collect();
        let mut slug = if parts.is_empty() {
            "note".to_string()
        } else {
            parts.join("/")
        };
        if slug == "index" || slug == "log" {
            slug = format!("page-{}", slug);
        }
        slug
    }

    fn folder_of(slug: &str) -> String {
        match slug.rsplit_once('/') {
            Some((dir, _)) => dir.to_string(),
            None => String::new(),
        }
    }

    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)
            .with_context(|| format!("creating wiki dir {}", dir.display()))?;
        let index = dir.join(INDEX_FILE);
        if !index.exists() {
            fs::write(&index, "# LLM Wiki Index\n")?;
        }
        let log = dir.join(LOG_FILE);
        if !log.exists() {
            fs::write(&log, "# LLM Wiki Log\n")?;
        }
        Ok(Self { dir })
    }

    fn page_path(&self, slug: &str) -> PathBuf {
        self.dir.join(format!("{}.md", slug))
    }

    fn collect_pages(&self, dir: &Path, prefix: &str, out: &mut Vec<WikiPageSummary>) {
        let rd = match fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(_) => return,
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if prefix.is_empty() {
                    if let Some(sub) = path.file_name().and_then(|s| s.to_str()) {
                        self.collect_pages(&path, sub, out);
                    }
                }
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let stem = match path.file_stem().and_then(|s| s.to_str()) {
                Some(n) => n.to_string(),
                None => continue,
            };
            if prefix.is_empty() && (stem == "index" || stem == "log") {
                continue;
            }
            let slug = if prefix.is_empty() {
                stem
            } else {
                format!("{}/{}", prefix, stem)
            };
            let content = match fs::read_to_string(&path) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let meta = match fs::metadata(&path) {
                Ok(m) => m,
                Err(_) => continue,
            };
            let updated_at = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            out.push(WikiPageSummary {
                folder: prefix.to_string(),
                title: title_of(&content, &slug),
                summary: summary_of(&content),
                slug,
                updated_at,
                bytes: meta.len() as usize,
            });
        }
    }

    pub fn list_pages(&self) -> Vec<WikiPageSummary> {
        let mut out = Vec::new();
        self.collect_pages(&self.dir, "", &mut out);
        out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then(a.slug.cmp(&b.slug)));
        out
    }

    pub fn read_page(&self, slug: &str) -> Result<WikiPage> {
        let slug = Self::sanitize_slug(slug);
        let path = self.page_path(&slug);
        let content = fs::read_to_string(&path)
            .with_context(|| format!("reading wiki page {}", path.display()))?;
        let meta = fs::metadata(&path)?;
        let updated_at = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let title = title_of(&content, &slug);
        let folder = Self::folder_of(&slug);
        Ok(WikiPage {
            slug,
            folder,
            title,
            content,
            updated_at,
        })
    }

    pub fn write_page(&self, slug: &str, content: &str, log_reason: &str) -> Result<WikiPage> {
        let slug = Self::sanitize_slug(slug);
        let path = self.page_path(&slug);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, content).with_context(|| format!("writing {}", path.display()))?;
        self.rebuild_index()?;
        self.append_log(&format!("write {} ({})", slug, log_reason))?;
        self.read_page(&slug)
    }

    pub fn delete_page(&self, slug: &str) -> Result<()> {
        let slug = Self::sanitize_slug(slug);
        let path = self.page_path(&slug);
        if path.exists() {
            fs::remove_file(&path).with_context(|| format!("removing {}", path.display()))?;
            if let Some(parent) = path.parent() {
                if parent != self.dir {
                    let _ = fs::remove_dir(parent);
                }
            }
        }
        self.rebuild_index()?;
        self.append_log(&format!("delete {}", slug))?;
        Ok(())
    }

    pub fn read_index(&self) -> String {
        fs::read_to_string(self.dir.join(INDEX_FILE)).unwrap_or_default()
    }

    pub fn read_log_tail(&self, max_lines: usize) -> String {
        let content = match fs::read_to_string(self.dir.join(LOG_FILE)) {
            Ok(c) => c,
            Err(_) => return String::new(),
        };
        let lines: Vec<&str> = content.lines().collect();
        let start = lines.len().saturating_sub(max_lines);
        lines[start..].join("\n")
    }

    pub fn rebuild_index(&self) -> Result<()> {
        let mut out = String::from("# LLM Wiki Index\n\n");
        for page in self.list_pages() {
            out.push_str(&format!(
                "- [[{}]] - {}: {}\n",
                page.slug, page.title, page.summary
            ));
        }
        fs::write(self.dir.join(INDEX_FILE), out)
            .context("writing index.md")
    }

    pub fn append_log(&self, line: &str) -> Result<()> {
        let mut out = String::new();
        if let Ok(existing) = fs::read_to_string(self.dir.join(LOG_FILE)) {
            out = existing;
            if !out.ends_with('\n') && !out.is_empty() {
                out.push('\n');
            }
        }
        out.push_str(&format!("- {} {}\n", now_unix(), line));
        fs::write(self.dir.join(LOG_FILE), out).context("writing log.md")
    }

    pub fn retrieve_relevant_pages(&self, query: &str, max_pages: usize) -> Vec<(WikiPage, u32)> {
        let mut qtokens = tokenize(query);
        qtokens.sort();
        qtokens.dedup();
        let mut scored: Vec<(WikiPage, u32)> = Vec::new();
        for summary in self.list_pages() {
            let page = match self.read_page(&summary.slug) {
                Ok(p) => p,
                Err(_) => continue,
            };
            let slug_tokens: Vec<String> = tokenize(&page.slug);
            let title_tokens: Vec<String> = tokenize(&page.title);
            let heading_tokens: Vec<String> = extract_heading_and_bold_tokens(&page.content);
            let content_tokens: Vec<String> = tokenize(&page.content);
            let mut score: u32 = 0;
            let mut title_or_slug_hit = false;
            let mut heading_hit = false;
            let mut max_body_hits: usize = 0;
            let mut distinct_hits: u32 = 0;
            for qt in &qtokens {
                let mut matched_this = false;
                if slug_tokens.iter().any(|t| token_matches(t, qt)) {
                    score += 5;
                    title_or_slug_hit = true;
                    matched_this = true;
                }
                if title_tokens.iter().any(|t| token_matches(t, qt)) {
                    score += 4;
                    title_or_slug_hit = true;
                    matched_this = true;
                }
                if heading_tokens.iter().any(|t| token_matches(t, qt)) {
                    score += 3;
                    heading_hit = true;
                    matched_this = true;
                }
                let hits = content_tokens.iter().filter(|t| token_matches(t, qt)).count();
                if hits > 0 {
                    score += hits.min(3) as u32;
                    if hits > max_body_hits {
                        max_body_hits = hits;
                    }
                    matched_this = true;
                }
                if matched_this {
                    distinct_hits += 1;
                }
            }
            let admitted = title_or_slug_hit
                || (distinct_hits >= 2 && score >= 4)
                || (distinct_hits == 1 && qtokens.len() <= 2 && (heading_hit || max_body_hits >= 2));
            if admitted {
                scored.push((page, score));
            }
        }
        scored.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.slug.cmp(&b.0.slug)));
        scored.truncate(max_pages);
        scored
    }

    pub fn build_wiki_system_block(&self, query: &str, max_pages: usize) -> String {
        let pages = self.retrieve_relevant_pages(query, max_pages);
        if pages.is_empty() {
            return String::new();
        }
        let mut out = String::from("[LLM WIKI]\nRelevant pages from the local wiki:\n");
        for (page, _score) in &pages {
            let header = format!("\n## {} ({})\n", page.title, page.slug);
            if out.len() + header.len() >= BLOCK_MAX {
                break;
            }
            out.push_str(&header);
            let budget = BLOCK_MAX.saturating_sub(out.len());
            if budget == 0 {
                break;
            }
            let mut body: String = page.content.chars().take(budget).collect();
            if page.content.chars().count() > budget {
                body.push_str("...");
            }
            out.push_str(&body);
            if !body.ends_with('\n') {
                out.push('\n');
            }
            if out.len() >= BLOCK_MAX {
                break;
            }
        }
        let mut safe_end = BLOCK_MAX.min(out.len());
        while safe_end > 0 && !out.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        out.truncate(safe_end);
        out
    }
}

pub fn parse_wiki_updates(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cur_slug: Option<String> = None;
    let mut buf = String::new();
    for line in raw.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("<<<WIKI_PAGE:") {
            cur_slug = Some(rest.trim().to_string());
            buf.clear();
            continue;
        }
        if t.starts_with(">>>END_PAGE") {
            if let Some(slug) = cur_slug.take() {
                out.push((WikiStore::sanitize_slug(&slug), buf.trim().to_string()));
            }
            continue;
        }
        if cur_slug.is_some() {
            buf.push_str(line);
            buf.push('\n');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_store() -> (WikiStore, PathBuf) {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "wiki_test_{}_{}_{}",
            std::process::id(),
            nanos,
            n
        ));
        let store = WikiStore::open(&dir).expect("open store");
        (store, dir)
    }

    #[test]
    fn test_sanitize_slug() {
        assert_eq!(WikiStore::sanitize_slug("Machine Learning"), "machine-learning");
    }

    #[test]
    fn test_sanitize_slug_basic() {
        assert_eq!(WikiStore::sanitize_slug("Machine Learning"), "machine-learning");
        assert_eq!(WikiStore::sanitize_slug("  Rust/Ownership  "), "rust/ownership");
        assert_eq!(WikiStore::sanitize_slug("A!!B??"), "ab");
        assert_eq!(WikiStore::sanitize_slug("my_note-1"), "my_note-1");
        assert_eq!(WikiStore::sanitize_slug("///"), "note");
        assert_eq!(WikiStore::sanitize_slug(""), "note");
        assert_eq!(WikiStore::sanitize_slug("index"), "page-index");
        assert_eq!(WikiStore::sanitize_slug("Log"), "page-log");
        assert_eq!(WikiStore::sanitize_slug("a   b   c"), "a-b-c");
    }

    #[test]
    fn test_parse_wiki_updates() {
        let raw = "preamble\n<<<WIKI_PAGE: Rust Ownership\n# Ownership\nBorrowing rules.\n>>>END_PAGE\nnoise\n<<<WIKI_PAGE: Async/Await\n# Async\nAwaiting futures.\n>>>END_PAGE";
        let parsed = parse_wiki_updates(raw);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].0, "rust-ownership");
        assert_eq!(parsed[0].1, "# Ownership\nBorrowing rules.");
        assert_eq!(parsed[1].0, "async/await");
        assert_eq!(parsed[1].1, "# Async\nAwaiting futures.");
    }

    #[test]
    fn test_write_read_list_delete_index_log() -> Result<()> {
        let (store, dir) = temp_store();
        assert!(dir.join("index.md").exists());
        assert!(dir.join("log.md").exists());

        let page = store.write_page(
            "Rust Ownership",
            "# Ownership\nOwnership tracks memory lifetimes.\n",
            "initial import",
        )?;
        assert_eq!(page.slug, "rust-ownership");
        assert_eq!(page.title, "Ownership");
        assert!(page.updated_at > 0);

        store.write_page(
            "Async Await",
            "# Async\nAwaiting futures yields concurrency.\n",
            "initial import",
        )?;

        let read = store.read_page("rust-ownership")?;
        assert!(read.content.contains("Borrowing") || read.content.contains("Ownership"));

        let pages = store.list_pages();
        assert_eq!(pages.len(), 2);
        let own = pages.iter().find(|p| p.slug == "rust-ownership").unwrap();
        assert_eq!(own.bytes, read.content.len());
        assert!(pages[0].updated_at >= pages[1].updated_at);
        assert_eq!(own.summary, "Ownership tracks memory lifetimes.");

        let index = store.read_index();
        assert!(index.starts_with("# LLM Wiki Index"));
        assert!(index.contains("- [[rust-ownership]] - Ownership:"));
        assert!(index.contains("- [[async-await]] - Async:"));

        let log = store.read_log_tail(10);
        assert!(log.contains("write rust-ownership (initial import)"));
        assert!(log.contains("write async-await (initial import)"));

        store.delete_page("async-await")?;
        assert!(!dir.join("async-await.md").exists());
        assert_eq!(store.list_pages().len(), 1);
        assert!(!store.read_index().contains("[[async-await]]"));
        assert!(store.read_log_tail(10).contains("delete async-await"));

        assert!(store.read_page("missing").is_err());
        assert!(store.delete_page("missing").is_ok());

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_retrieve_relevant_pages() -> Result<()> {
        let (store, dir) = temp_store();
        store.write_page(
            "Rust Ownership",
            "# Ownership\nOwnership and borrowing keep memory safe.\n",
            "t",
        )?;
        store.write_page(
            "Python Packaging",
            "# Packaging\nVirtualenvs and wheels for python packages.\n",
            "t",
        )?;
        store.write_page(
            "Borrow Checking",
            "# Borrow Checking\nBorrowed references and lifetimes in rust.\n",
            "t",
        )?;

        let hits = store.retrieve_relevant_pages("ownership borrowing", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].0.slug, "rust-ownership");
        assert!(hits.iter().all(|(_, s)| *s > 0));

        let none = store.retrieve_relevant_pages("zzz qqq", 5);
        assert!(none.is_empty());

        let limited = store.retrieve_relevant_pages("ownership", 1);
        assert_eq!(limited.len(), 1);

        let block = store.build_wiki_system_block("ownership", 5);
        assert!(block.starts_with("[LLM WIKI]"));
        assert!(block.contains("rust-ownership"));
        assert!(block.len() <= BLOCK_MAX);
        assert_eq!(store.build_wiki_system_block("zzz qqq", 5), "");

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_retrieve_mentalist_short_query() -> Result<()> {
        let (store, dir) = temp_store();
        store.write_page(
            "mentalist/the-mentalist",
            "# Менталист\n\n## Персонажи\n**Патрик Джейн** — бывший медиум, консультант КБР.\n**Красный Джон** — серийный убийца (шериф Томас МакАллистер).\n**Тереза Лисбон** — старший агент КБР.\n",
            "t",
        )?;

        let hits1 = store.retrieve_relevant_pages("кто такой патрик джейн", 3);
        assert_eq!(hits1.len(), 1);
        assert_eq!(hits1[0].0.slug, "mentalist/the-mentalist");

        let hits2 = store.retrieve_relevant_pages("красный джон", 3);
        assert_eq!(hits2.len(), 1);

        let hits3 = store.retrieve_relevant_pages("кто такая лисбон", 3);
        assert_eq!(hits3.len(), 1);

        let noise = store.retrieve_relevant_pages("напиши сортировку на rust", 3);
        assert!(noise.is_empty());

        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
