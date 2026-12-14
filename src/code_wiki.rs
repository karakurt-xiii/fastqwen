use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn make_id(prefix: &str) -> String {
    let n = ID_COUNTER.fetch_add(1, Ordering::SeqCst);
    format!("{}_{}_{}", prefix, now_unix_ms(), n)
}

pub fn slugify_ascii(name: &str) -> String {
    let name = name.strip_suffix(".md").unwrap_or(name);
    let mut out = String::new();
    let mut last_sep = false;
    for c in name.chars() {
        let lc = c.to_ascii_lowercase();
        if lc.is_ascii_alphanumeric() || lc == '_' || lc == '-' {
            out.push(lc);
            last_sep = false;
        } else if !last_sep && !out.is_empty() {
            out.push('-');
            last_sep = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "note".to_string()
    } else {
        out
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodeProject {
    pub id: String,
    pub name: String,
    pub root_path: String,
    #[serde(default)]
    pub verify_cmd: String,
    #[serde(default)]
    pub full_access: bool,
    pub created_at: u64,
    pub updated_at: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanStep {
    pub title: String,
    pub status: String,
    #[serde(default)]
    pub detail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FileDiffEntry {
    pub path: String,
    pub was_new: bool,
    pub added: usize,
    pub removed: usize,
    pub diff: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub id: String,
    pub created_at: u64,
    pub label: String,
    pub files: Vec<FileDiffEntry>,
    #[serde(default)]
    pub rolled_back: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodeToolTrace {
    pub id: String,
    pub name: String,
    pub args_preview: String,
    pub output_preview: String,
    pub ok: bool,
    pub duration_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodeChatMsg {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub thinking: String,
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub images: Vec<String>,
    #[serde(default)]
    pub tool_traces: Vec<CodeToolTrace>,
    #[serde(default)]
    pub checkpoint_id: Option<String>,
    #[serde(default)]
    pub diffs: Vec<FileDiffEntry>,
    #[serde(default)]
    pub tok_s: f64,
    pub ts: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodeChatSummary {
    pub id: String,
    pub title: String,
    pub updated_at: u64,
    pub msg_count: usize,
    pub plan_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodeChatSession {
    pub id: String,
    pub project_id: String,
    pub title: String,
    pub created_at: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub web_mode: String,
    #[serde(default)]
    pub plan: Vec<PlanStep>,
    #[serde(default)]
    pub plan_approved: bool,
    #[serde(default)]
    pub checkpoints: Vec<CheckpointMeta>,
    pub messages: Vec<CodeChatMsg>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WikiPageMeta {
    pub scope: String,
    pub slug: String,
    pub title: String,
    pub size_bytes: usize,
    pub updated_at: u64,
}

pub struct CodeWikiStore {
    root: PathBuf,
}

impl CodeWikiStore {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root).context("create wiki root")?;
        let skills = root.join("skills");
        fs::create_dir_all(&skills).context("create skills dir")?;

        let mistakes = root.join("mistakes.md");
        if !mistakes.exists() {
            fs::write(&mistakes, "# Mistakes\n\n")?;
        }

        let has_md = fs::read_dir(&skills)?
            .filter_map(|e| e.ok())
            .any(|e| e.path().extension().map(|x| x == "md").unwrap_or(false));

        if !has_md {
            fs::write(
                skills.join("rust-cuda-windows.md"),
                "# Rust CUDA Windows\n\nUse `nvcc` for CUDA, link with `cudaapi`. WSL is often easier.\n",
            )?;
            fs::write(
                skills.join("react-mobile-ui.md"),
                "# React Mobile UI\n\nPrefer flexbox, test on small screens, avoid hover-only interactions.\n",
            )?;
            fs::write(
                skills.join("sherlock-debug.md"),
                "# Sherlock Debug\n\nAdd logs, isolate inputs, binary search the failure, check assumptions.\n",
            )?;
            fs::write(
                skills.join("safe-refactor.md"),
                "# Safe Refactor\n\nMake tests pass first, refactor in small steps, verify after each change.\n",
            )?;
        }

        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn read_global_page(&self, slug: &str) -> Result<String> {
        let path = self.root.join(format!("{}.md", slug));
        fs::read_to_string(&path).with_context(|| format!("read global page {}", slug))
    }

    pub fn write_global_page(&self, slug: &str, content: &str) -> Result<()> {
        fs::write(self.root.join(format!("{}.md", slug)), content)
            .with_context(|| format!("write global page {}", slug))
    }

    pub fn delete_global_page(&self, slug: &str) -> Result<()> {
        let path = self.root.join(format!("{}.md", slug));
        if path.exists() {
            fs::remove_file(&path)?;
        }
        Ok(())
    }

    pub fn list_global_pages(&self) -> Result<Vec<WikiPageMeta>> {
        let mut out = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().map(|x| x == "md").unwrap_or(false) {
                let meta = fs::metadata(&path)?;
                let slug = path
                    .file_stem()
                    .and_then(|x| x.to_str())
                    .unwrap_or("note")
                    .to_string();
                let content = fs::read_to_string(&path).unwrap_or_default();
                let title = content
                    .lines()
                    .find(|l| l.starts_with("# "))
                    .map(|l| l[2..].trim().to_string())
                    .unwrap_or_else(|| slug.clone());
                out.push(WikiPageMeta {
                    scope: "global".to_string(),
                    slug,
                    title,
                    size_bytes: meta.len() as usize,
                    updated_at: meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0),
                });
            }
        }
        out.sort_by(|a, b| a.slug.cmp(&b.slug));
        Ok(out)
    }

    pub fn list_skills(&self) -> Result<Vec<WikiPageMeta>> {
        let mut out = Vec::new();
        let skills = self.root.join("skills");
        for entry in fs::read_dir(&skills)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().map(|x| x == "md").unwrap_or(false) {
                let meta = fs::metadata(&path)?;
                let slug = path
                    .file_stem()
                    .and_then(|x| x.to_str())
                    .unwrap_or("note")
                    .to_string();
                let content = fs::read_to_string(&path).unwrap_or_default();
                let title = content
                    .lines()
                    .find(|l| l.starts_with("# "))
                    .map(|l| l[2..].trim().to_string())
                    .unwrap_or_else(|| slug.clone());
                out.push(WikiPageMeta {
                    scope: "skill".to_string(),
                    slug,
                    title,
                    size_bytes: meta.len() as usize,
                    updated_at: meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0),
                });
            }
        }
        out.sort_by(|a, b| a.slug.cmp(&b.slug));
        Ok(out)
    }

    pub fn read_skill(&self, slug: &str) -> Result<String> {
        let path = self.root.join("skills").join(format!("{}.md", slug));
        fs::read_to_string(&path).with_context(|| format!("read skill {}", slug))
    }

    pub fn write_skill(&self, slug: &str, content: &str) -> Result<()> {
        fs::write(self.root.join("skills").join(format!("{}.md", slug)), content)
            .with_context(|| format!("write skill {}", slug))
    }

    pub fn delete_skill(&self, slug: &str) -> Result<()> {
        let path = self.root.join("skills").join(format!("{}.md", slug));
        if path.exists() {
            fs::remove_file(&path)?;
        }
        Ok(())
    }

    pub fn skills_index_compact(&self) -> String {
        let mut out = String::new();
        for meta in self.list_skills().unwrap_or_default() {
            out.push_str(&format!("- {}: {}\n", meta.slug, meta.title));
        }
        out
    }

    pub fn append_mistake(&self, project_wiki_dir: Option<&Path>, entry: &str) -> Result<bool> {
        let norm = entry.trim().to_lowercase();
        if norm.is_empty() {
            return Ok(false);
        }
        let path = match project_wiki_dir {
            Some(dir) => dir.join("mistakes.md"),
            None => self.root.join("mistakes.md"),
        };
        let existing = fs::read_to_string(&path).unwrap_or_default();
        for line in existing.lines() {
            if line.trim_start().starts_with("- ") && line.trim_start()[2..].trim().to_lowercase() == norm {
                return Ok(false);
            }
        }
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
        writeln!(f, "- {}", entry.trim())?;
        Ok(true)
    }
}

pub struct CodeProjectStore {
    root: PathBuf,
}

impl CodeProjectStore {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root).context("create projects root")?;
        Ok(Self { root })
    }

    pub fn project_dir(&self, pid: &str) -> PathBuf {
        self.root.join(pid)
    }

    pub fn project_wiki_dir(&self, pid: &str) -> PathBuf {
        self.project_dir(pid).join("wiki")
    }

    pub fn list_projects(&self) -> Result<Vec<CodeProject>> {
        let mut out = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                let meta_path = path.join("project.json");
                if meta_path.exists() {
                    let text = fs::read_to_string(&meta_path)?;
                    let proj: CodeProject = serde_json::from_str(&text)?;
                    out.push(proj);
                }
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    pub fn get_project(&self, pid: &str) -> Result<CodeProject> {
        let path = self.project_dir(pid).join("project.json");
        let text = fs::read_to_string(&path).with_context(|| format!("read project {}", pid))?;
        serde_json::from_str(&text).with_context(|| format!("parse project {}", pid))
    }

    pub fn create_project(
        &self,
        name: &str,
        root_path: &str,
        verify_cmd: &str,
        full_access: bool,
    ) -> Result<CodeProject> {
        let id = make_id("proj");
        let dir = self.project_dir(&id);
        fs::create_dir_all(&dir)?;
        fs::create_dir_all(dir.join("wiki"))?;
        fs::create_dir_all(dir.join("chats"))?;
        fs::create_dir_all(dir.join("snapshots"))?;

        let now = now_unix_ms();
        let proj = CodeProject {
            id: id.clone(),
            name: name.to_string(),
            root_path: root_path.to_string(),
            verify_cmd: verify_cmd.to_string(),
            full_access,
            created_at: now,
            updated_at: now,
        };

        fs::write(
            dir.join("project.json"),
            serde_json::to_string_pretty(&proj)?,
        )?;
        fs::write(
            dir.join("wiki").join("code_map.md"),
            &generate_code_map(Path::new(root_path)),
        )?;
        fs::write(dir.join("wiki").join("architecture.md"), "# Architecture\n")?;
        fs::write(dir.join("wiki").join("mistakes.md"), "# Mistakes\n")?;

        Ok(proj)
    }

    pub fn update_project(
        &self,
        pid: &str,
        name: &str,
        root_path: &str,
        verify_cmd: &str,
        full_access: bool,
    ) -> Result<CodeProject> {
        let mut proj = self.get_project(pid)?;
        proj.name = name.to_string();
        proj.root_path = root_path.to_string();
        proj.verify_cmd = verify_cmd.to_string();
        proj.full_access = full_access;
        proj.updated_at = now_unix_ms();
        fs::write(
            self.project_dir(pid).join("project.json"),
            serde_json::to_string_pretty(&proj)?,
        )?;
        Ok(proj)
    }

    pub fn delete_project(&self, pid: &str) -> Result<()> {
        let dir = self.project_dir(pid);
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        Ok(())
    }

    pub fn list_project_wiki(&self, pid: &str) -> Result<Vec<WikiPageMeta>> {
        let mut out = Vec::new();
        let dir = self.project_wiki_dir(pid);
        if !dir.exists() {
            return Ok(out);
        }
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().map(|x| x == "md").unwrap_or(false) {
                let meta = fs::metadata(&path)?;
                let slug = path
                    .file_stem()
                    .and_then(|x| x.to_str())
                    .unwrap_or("note")
                    .to_string();
                let content = fs::read_to_string(&path).unwrap_or_default();
                let title = content
                    .lines()
                    .find(|l| l.starts_with("# "))
                    .map(|l| l[2..].trim().to_string())
                    .unwrap_or_else(|| slug.clone());
                out.push(WikiPageMeta {
                    scope: "project".to_string(),
                    slug,
                    title,
                    size_bytes: meta.len() as usize,
                    updated_at: meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0),
                });
            }
        }
        out.sort_by(|a, b| a.slug.cmp(&b.slug));
        Ok(out)
    }

    pub fn read_project_wiki(&self, pid: &str, slug: &str) -> Result<String> {
        let path = self.project_wiki_dir(pid).join(format!("{}.md", slug));
        fs::read_to_string(&path).with_context(|| format!("read project wiki {}", slug))
    }

    pub fn write_project_wiki(&self, pid: &str, slug: &str, content: &str) -> Result<()> {
        fs::write(
            self.project_wiki_dir(pid).join(format!("{}.md", slug)),
            content,
        )
        .with_context(|| format!("write project wiki {}", slug))
    }

    pub fn delete_project_wiki(&self, pid: &str, slug: &str) -> Result<()> {
        let path = self.project_wiki_dir(pid).join(format!("{}.md", slug));
        if path.exists() {
            fs::remove_file(&path)?;
        }
        Ok(())
    }

    pub fn reindex_project(&self, pid: &str) -> Result<String> {
        let proj = self.get_project(pid)?;
        let map = generate_code_map(Path::new(&proj.root_path));
        fs::write(self.project_wiki_dir(pid).join("code_map.md"), &map)?;
        Ok(map)
    }

    pub fn list_chats(&self, pid: &str) -> Result<Vec<CodeChatSummary>> {
        let mut out = Vec::new();
        let dir = self.project_dir(pid).join("chats");
        if !dir.exists() {
            return Ok(out);
        }
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().map(|x| x == "json").unwrap_or(false) {
                let text = fs::read_to_string(&path)?;
                let session: CodeChatSession = serde_json::from_str(&text)?;
                out.push(CodeChatSummary {
                    id: session.id,
                    title: session.title,
                    updated_at: session.updated_at,
                    msg_count: session.messages.len(),
                    plan_count: session.plan.len(),
                });
            }
        }
        out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        Ok(out)
    }

    pub fn create_chat(&self, pid: &str, title: Option<&str>) -> Result<CodeChatSession> {
        let id = make_id("chat");
        let now = now_unix_ms();
        let session = CodeChatSession {
            id: id.clone(),
            project_id: pid.to_string(),
            title: title.unwrap_or("New Chat").to_string(),
            created_at: now,
            updated_at: now,
            mode: String::new(),
            web_mode: String::new(),
            plan: Vec::new(),
            plan_approved: false,
            checkpoints: Vec::new(),
            messages: Vec::new(),
        };
        fs::create_dir_all(self.project_dir(pid).join("chats"))?;
        fs::write(
            self.project_dir(pid).join("chats").join(format!("{}.json", id)),
            serde_json::to_string_pretty(&session)?,
        )?;
        Ok(session)
    }

    pub fn load_chat(&self, pid: &str, cid: &str) -> Result<CodeChatSession> {
        let path = self.project_dir(pid).join("chats").join(format!("{}.json", cid));
        let text = fs::read_to_string(&path).with_context(|| format!("read chat {}", cid))?;
        serde_json::from_str(&text).with_context(|| format!("parse chat {}", cid))
    }

    pub fn save_chat(&self, session: &CodeChatSession) -> Result<()> {
        let dir = self
            .project_dir(&session.project_id)
            .join("chats");
        fs::create_dir_all(&dir)?;
        fs::write(
            dir.join(format!("{}.json", session.id)),
            serde_json::to_string_pretty(session)?,
        )?;
        Ok(())
    }

    pub fn delete_chat(&self, pid: &str, cid: &str) -> Result<()> {
        let path = self.project_dir(pid).join("chats").join(format!("{}.json", cid));
        if path.exists() {
            fs::remove_file(&path)?;
        }
        Ok(())
    }
}

pub fn generate_code_map(root_path: &Path) -> String {
    let mut out = String::from("# Code Map\n\n");
    let mut count = 0;
    let skip_dirs = [
        ".git",
        "target",
        "node_modules",
        "dist",
        "build",
        "__pycache__",
        ".venv",
        "venv",
        "fq_chats",
        "fq_projects",
        "fq_wiki",
        "fq_worlds",
        "fq_uploads",
        "fq_code_wiki",
    ];

    fn walk(
        dir: &Path,
        depth: usize,
        count: &mut usize,
        out: &mut String,
        skip_dirs: &[&str],
    ) -> std::io::Result<()> {
        if depth > 6 || *count >= 250 || out.len() > 12000 {
            return Ok(());
        }
        let mut entries: Vec<_> = fs::read_dir(dir)?.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.path());
        for entry in entries {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if path.is_dir() {
                if skip_dirs.contains(&name.as_str()) {
                    continue;
                }
                walk(&path, depth + 1, count, out, skip_dirs)?;
            } else {
                let ext = path.extension().and_then(|x| x.to_str()).unwrap_or("");
                let is_src = matches!(
                    ext,
                    "rs" | "cu" | "cpp" | "cc" | "hpp" | "py" | "ts" | "tsx" | "js" | "jsx" | "go"
                );
                if !is_src {
                    continue;
                }
                *count += 1;
                if *count > 250 || out.len() > 12000 {
                    return Ok(());
                }
                out.push_str(&format!("\n## {}\n", path.display()));
                if let Ok(text) = fs::read_to_string(&path) {
                    for (i, line) in text.lines().enumerate() {
                        let t = line.trim();
                        let sym = if ext == "rs" || ext == "cu" || ext == "cpp" || ext == "cc" || ext == "hpp" {
                            if t.starts_with("fn ") || t.starts_with("pub fn ") || t.starts_with("struct ") || t.starts_with("pub struct ") || t.starts_with("enum ") || t.starts_with("pub enum ") || t.starts_with("trait ") || t.starts_with("pub trait ") || t.starts_with("impl ") || t.starts_with("mod ") || t.starts_with("pub mod ") || t.starts_with("class ") {
                                t.to_string()
                            } else {
                                continue;
                            }
                        } else if ext == "py" {
                            if t.starts_with("def ") || t.starts_with("class ") {
                                t.to_string()
                            } else {
                                continue;
                            }
                        } else if ext == "go" {
                            if t.starts_with("func ") || t.starts_with("type ") {
                                t.to_string()
                            } else {
                                continue;
                            }
                        } else {
                            if t.starts_with("function ")
                                || t.starts_with("export function ")
                                || t.starts_with("export const ")
                                || t.starts_with("export interface ")
                                || t.starts_with("export type ")
                                || t.starts_with("class ")
                            {
                                t.to_string()
                            } else {
                                continue;
                            }
                        };
                        let short: String = sym.chars().take(90).collect();
                        out.push_str(&format!("  L{}: {}\n", i + 1, short));
                        if out.len() > 12000 {
                            return Ok(());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    let _ = walk(root_path, 0, &mut count, &mut out, &skip_dirs);
    if out.len() > 12000 {
        let mut cut = 12000;
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out.push_str("\n... [code_map truncated]\n");
    }
    out
}

pub fn compute_compact_diff(path: &str, old_text: &str, new_text: &str) -> FileDiffEntry {
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();
    let mut prefix = 0usize;
    while prefix < old_lines.len() && prefix < new_lines.len() && old_lines[prefix] == new_lines[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < old_lines.len().saturating_sub(prefix)
        && suffix < new_lines.len().saturating_sub(prefix)
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let old_mid = &old_lines[prefix..old_lines.len() - suffix];
    let new_mid = &new_lines[prefix..new_lines.len() - suffix];
    let removed = old_mid.len();
    let added = new_mid.len();

    let mut diff_lines: Vec<String> = Vec::new();
    if removed > 0 || added > 0 {
        diff_lines.push(format!("@@ -{},{} +{},{} @@ {}", prefix + 1, removed, prefix + 1, added, path));
        let ctx_start = prefix.saturating_sub(2);
        for l in &old_lines[ctx_start..prefix] {
            diff_lines.push(format!(" {}", l));
        }
        for l in old_mid {
            diff_lines.push(format!("-{}", l));
            if diff_lines.len() >= 115 {
                break;
            }
        }
        for l in new_mid {
            if diff_lines.len() >= 118 {
                break;
            }
            diff_lines.push(format!("+{}", l));
        }
        let tail_start = old_lines.len() - suffix;
        let tail_end = (tail_start + 2).min(old_lines.len());
        for l in &old_lines[tail_start..tail_end] {
            if diff_lines.len() >= 120 {
                break;
            }
            diff_lines.push(format!(" {}", l));
        }
    }

    FileDiffEntry {
        path: path.to_string(),
        was_new: old_text.is_empty() && !new_text.is_empty(),
        added,
        removed,
        diff: diff_lines.join("\n"),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct BackupRecord {
    abs_path: String,
    display_path: String,
    was_new: bool,
    backup_file: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CheckpointManifest {
    meta: CheckpointMeta,
    backups: Vec<BackupRecord>,
}

pub struct CheckpointStore {
    cp_dir: PathBuf,
    cp_id: String,
    label: String,
    created_at: u64,
    backups: Vec<BackupRecord>,
    diffs: Vec<FileDiffEntry>,
}

impl CheckpointStore {
    pub fn begin(project_dir: &Path, label: &str) -> Result<Self> {
        let cp_id = make_id("cp");
        let cp_dir = project_dir.join("snapshots").join(&cp_id);
        fs::create_dir_all(&cp_dir)?;
        Ok(Self {
            cp_dir,
            cp_id,
            label: label.to_string(),
            created_at: now_unix_ms(),
            backups: Vec::new(),
            diffs: Vec::new(),
        })
    }

    pub fn id(&self) -> &str {
        &self.cp_id
    }

    pub fn backup_before_write(&mut self, abs_path: &Path, display_path: &str) -> Result<bool> {
        let abs_str = abs_path.display().to_string();
        if let Some(existing) = self.backups.iter().find(|b| b.abs_path == abs_str) {
            return Ok(existing.was_new);
        }
        if abs_path.exists() {
            let bak_name = format!("b_{}.bak", self.backups.len());
            let bak_path = self.cp_dir.join(&bak_name);
            fs::copy(abs_path, &bak_path)?;
            self.backups.push(BackupRecord {
                abs_path: abs_str,
                display_path: display_path.to_string(),
                was_new: false,
                backup_file: Some(bak_name),
            });
            Ok(false)
        } else {
            self.backups.push(BackupRecord {
                abs_path: abs_str,
                display_path: display_path.to_string(),
                was_new: true,
                backup_file: None,
            });
            Ok(true)
        }
    }

    pub fn record_diff(&mut self, entry: FileDiffEntry) {
        if let Some(slot) = self.diffs.iter_mut().find(|d| d.path == entry.path) {
            *slot = entry;
        } else {
            self.diffs.push(entry);
        }
    }

    pub fn finalize(self) -> Result<Option<CheckpointMeta>> {
        if self.backups.is_empty() {
            let _ = fs::remove_dir_all(&self.cp_dir);
            return Ok(None);
        }
        let meta = CheckpointMeta {
            id: self.cp_id,
            created_at: self.created_at,
            label: self.label,
            files: self.diffs,
            rolled_back: false,
        };
        let manifest = CheckpointManifest {
            meta: meta.clone(),
            backups: self.backups,
        };
        fs::write(
            self.cp_dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
        Ok(Some(meta))
    }

    pub fn rollback(project_dir: &Path, cp_id: &str) -> Result<Vec<String>> {
        let cp_dir = project_dir.join("snapshots").join(cp_id);
        let manifest_path = cp_dir.join("manifest.json");
        let raw = fs::read_to_string(&manifest_path)
            .with_context(|| format!("Checkpoint manifest not found: {}", cp_id))?;
        let mut manifest: CheckpointManifest = serde_json::from_str(&raw)?;
        let mut affected = Vec::new();
        for b in &manifest.backups {
            let target = PathBuf::from(&b.abs_path);
            if b.was_new {
                if target.exists() {
                    let _ = fs::remove_file(&target);
                }
            } else if let Some(ref bak_name) = b.backup_file {
                let bak_path = cp_dir.join(bak_name);
                if let Some(parent) = target.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                fs::copy(&bak_path, &target)?;
            }
            affected.push(b.display_path.clone());
        }
        manifest.meta.rolled_back = true;
        let _ = fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?);
        Ok(affected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wiki_store_seeds_skills_and_dedups_mistakes() {
        let dir = std::env::temp_dir().join(make_id("fq_wiki_test"));
        let store = CodeWikiStore::new(&dir).unwrap();
        let skills = store.list_skills().unwrap();
        assert!(skills.len() >= 4);
        assert!(store.append_mistake(None, "PowerShell 5.1 has no && operator").unwrap());
        assert!(!store.append_mistake(None, "PowerShell 5.1 has no && operator").unwrap());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_generate_code_map_and_ignores_target() {
        let dir = std::env::temp_dir().join(make_id("fq_cmap_test"));
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(dir.join("target")).unwrap();
        fs::write(dir.join("src/lib.rs"), "pub fn hello() {}\nstruct World;\n").unwrap();
        fs::write(dir.join("target/ignored.rs"), "pub fn should_not_appear() {}\n").unwrap();
        let map = generate_code_map(&dir);
        assert!(map.contains("L1: pub fn hello()"));
        assert!(!map.contains("should_not_appear"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_checkpoint_backup_and_rollback() {
        let base = std::env::temp_dir().join(make_id("fq_cp_test"));
        let proj_dir = base.join("proj_meta");
        let work_dir = base.join("work");
        fs::create_dir_all(&proj_dir).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        let f1 = work_dir.join("a.txt");
        let f2 = work_dir.join("b.txt");
        fs::write(&f1, "v1\n").unwrap();

        let mut cp = CheckpointStore::begin(&proj_dir, "step1").unwrap();
        let cp_id = cp.id().to_string();
        assert!(!cp.backup_before_write(&f1, "a.txt").unwrap());
        fs::write(&f1, "v2\n").unwrap();
        cp.record_diff(compute_compact_diff("a.txt", "v1\n", "v2\n"));
        assert!(cp.backup_before_write(&f2, "b.txt").unwrap());
        fs::write(&f2, "new\n").unwrap();
        cp.record_diff(compute_compact_diff("b.txt", "", "new\n"));
        let meta = cp.finalize().unwrap().unwrap();
        assert_eq!(meta.files.len(), 2);

        let restored = CheckpointStore::rollback(&proj_dir, &cp_id).unwrap();
        assert_eq!(restored.len(), 2);
        assert_eq!(fs::read_to_string(&f1).unwrap(), "v1\n");
        assert!(!f2.exists());
        let _ = fs::remove_dir_all(&base);
    }
}
