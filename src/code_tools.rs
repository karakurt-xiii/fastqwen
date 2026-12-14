use std::{
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use anyhow::{anyhow, Result};
use serde_json::{json, Value};

use crate::code_env::build_cargo_path_env;
use crate::code_wiki::{
    compute_compact_diff, CheckpointStore, CodeProject, CodeProjectStore, CodeWikiStore,
    FileDiffEntry, PlanStep,
};
use crate::web_tools::{execute_builtin_web_tool, builtin_web_tools_json, ParsedToolCall, WebMode};

pub struct ToolExecContext<'a> {
    pub project: &'a CodeProject,
    pub projects: &'a CodeProjectStore,
    pub wiki: &'a CodeWikiStore,
    pub checkpoint: &'a mut CheckpointStore,
    pub plan: &'a mut Vec<PlanStep>,
    pub plan_only: bool,
    pub web_mode: WebMode,
    pub full_access: bool,
}

pub struct ToolExecResult {
    pub output: String,
    pub summary: String,
    pub ok: bool,
    pub diff: Option<FileDiffEntry>,
    pub plan_changed: bool,
    pub shell_exit_code: Option<i32>,
}

pub fn code_tools_json(plan_only: bool, web_mode: WebMode) -> Vec<Value> {
    let mut tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "list_dir",
                "description": "List files and directories in a given path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Directory path." }
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file, optionally by line range.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "File path." },
                        "start_line": { "type": "integer", "description": "1-based start line." },
                        "end_line": { "type": "integer", "description": "1-based end line." }
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "search_code",
                "description": "Search for a substring in files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Search query." },
                        "glob": { "type": "string", "description": "Optional glob suffix or substring." }
                    },
                    "required": ["query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "code_wiki_read",
                "description": "Read a page from project or global code wiki.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "scope": { "type": "string", "description": "'project' or 'global'." },
                        "page": { "type": "string", "description": "Page slug (e.g. code_map, architecture, mistakes, env_map)." }
                    },
                    "required": ["scope", "page"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "skill_load",
                "description": "Load a skill definition.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "description": "Skill name." }
                    },
                    "required": ["name"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "plan_update",
                "description": "Update the execution plan.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "steps": { "type": "string", "description": "JSON array of steps." }
                    },
                    "required": ["steps"]
                }
            }
        }),
    ];

    if !plan_only {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit a file by replacing an exact unique target string.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "File path." },
                        "target": { "type": "string", "description": "Exact existing text to replace." },
                        "replacement": { "type": "string", "description": "Replacement text." }
                    },
                    "required": ["path", "target", "replacement"]
                }
            }
        }));
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a file with full content.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "File path." },
                        "content": { "type": "string", "description": "Full file content." }
                    },
                    "required": ["path", "content"]
                }
            }
        }));
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "run_shell",
                "description": "Run a PowerShell 5.1 command in the project directory (never use && or ||, use ; and $LASTEXITCODE).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "PowerShell command to execute." },
                        "timeout_sec": { "type": "integer", "description": "Timeout in seconds (1..120)." }
                    },
                    "required": ["command"]
                }
            }
        }));
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "code_wiki_write",
                "description": "Write or update a page in project or global code wiki (e.g. mistakes, architecture).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "scope": { "type": "string", "description": "'project' or 'global'." },
                        "page": { "type": "string", "description": "Page slug (e.g. mistakes, architecture)." },
                        "content": { "type": "string", "description": "Markdown content." }
                    },
                    "required": ["scope", "page", "content"]
                }
            }
        }));
    }

    if web_mode != WebMode::Off {
        tools.extend(builtin_web_tools_json());
    }

    tools
}

pub fn is_dangerous_command(cmd: &str) -> Option<&'static str> {
    let lower = cmd.to_lowercase();
    if lower.contains("fq_chats") {
        return Some("references fq_chats");
    }
    if lower.contains("format ") {
        return Some("format");
    }
    if lower.contains("diskpart") {
        return Some("diskpart");
    }
    if lower.contains("rd /s /q c:\\") {
        return Some("rd /s /q c:\\");
    }
    if lower.contains("rmdir /s /q c:\\") {
        return Some("rmdir /s /q c:\\");
    }
    if lower.contains("del /s /q c:\\") {
        return Some("del /s /q c:\\");
    }
    if lower.contains("remove-item") && (lower.contains("c:\\") || lower.contains("fq_chats")) {
        return Some("remove-item");
    }
    if lower.contains("rm -rf /") {
        return Some("rm -rf /");
    }
    if lower.contains("shutdown") {
        return Some("shutdown");
    }
    if lower.contains("bcdedit") {
        return Some("bcdedit");
    }
    None
}

pub fn resolve_project_path(root: &Path, raw: &str, allow_outside: bool) -> Result<PathBuf> {
    let raw_path = Path::new(raw);
    let joined = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        root.join(raw_path)
    };

    let mut normalized = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::ParentDir => {
                normalized.pop();
            }
            c => normalized.push(c),
        }
    }

    for comp in normalized.components() {
        if let Component::Normal(name) = comp {
            if name.to_string_lossy().to_lowercase() == "fq_chats" {
                return Err(anyhow!("fq_chats component not allowed"));
            }
        }
    }

    if !allow_outside {
        let mut root_norm = PathBuf::new();
        for comp in root.components() {
            match comp {
                Component::ParentDir => {
                    root_norm.pop();
                }
                c => root_norm.push(c),
            }
        }
        if !normalized.starts_with(&root_norm) {
            return Err(anyhow!("path escapes root"));
        }
    }

    Ok(normalized)
}

pub fn run_verify_command(root_path: &str, cmd: &str, timeout_sec: u64) -> (i32, String) {
    if let Some(reason) = is_dangerous_command(cmd) {
        return (-1, format!("Dangerous command blocked: {}", reason));
    }

    let mut command = Command::new("powershell.exe");
    command.args(["-NoProfile", "-NonInteractive", "-Command", cmd]);
    command.current_dir(root_path);
    command.env("PATH", build_cargo_path_env());
    command.env("CI", "true");
    command.env("npm_config_yes", "true");
    command.stdin(Stdio::null());
    command.stdout(Stdio::piped());
    command.stderr(Stdio::piped());

    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => return (-1, format!("Failed to spawn: {}", e)),
    };

    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();

    let out_tx = mpsc::channel();
    let err_tx = mpsc::channel();

    thread::spawn(move || {
        let mut buf = String::new();
        let _ = stdout.take(1024 * 1024).read_to_string(&mut buf);
        let _ = out_tx.0.send(buf);
    });

    thread::spawn(move || {
        let mut buf = String::new();
        let _ = stderr.take(1024 * 1024).read_to_string(&mut buf);
        let _ = err_tx.0.send(buf);
    });

    let timeout = Duration::from_secs(timeout_sec.clamp(1, 120));
    let start = Instant::now();
    let mut timed_out = false;

    loop {
        if start.elapsed() >= timeout {
            let _ = child.kill();
            timed_out = true;
            break;
        }
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => thread::sleep(Duration::from_millis(50)),
            Err(_) => break,
        }
    }

    let exit_code = if timed_out {
        -1
    } else {
        child.wait().map(|s| s.code().unwrap_or(-1)).unwrap_or(-1)
    };

    let mut out_str = String::new();
    let mut err_str = String::new();

    if let Ok(v) = out_tx.1.recv_timeout(Duration::from_millis(100)) {
        out_str = v;
    }
    if let Ok(v) = err_tx.1.recv_timeout(Duration::from_millis(100)) {
        err_str = v;
    }

    let mut combined = out_str;
    if !err_str.is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(&err_str);
    }
    if timed_out {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str("[Timed out]");
    }

    let final_str = compress_string(&combined);
    (exit_code, final_str)
}

fn compress_string(s: &str) -> String {
    if s.len() <= 4000 {
        return s.to_string();
    }
    let mut head = String::new();
    for c in s.chars() {
        if head.len() < 1800 {
            head.push(c);
        }
    }
    let chars: Vec<char> = s.chars().collect();
    let mut t_chars = Vec::new();
    for &c in chars.iter().rev() {
        if t_chars.len() < 1800 {
            t_chars.push(c);
        } else {
            break;
        }
    }
    t_chars.reverse();
    let tail_str: String = t_chars.into_iter().collect();
    let skipped = chars.len().saturating_sub(head.chars().count() + tail_str.chars().count());
    format!("{}\n... [truncated {} chars] ...\n{}", head, skipped, tail_str)
}

fn is_ignored_dir_name(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        ".git" | "target" | "node_modules" | "dist" | "build" | "__pycache__" | ".venv" | "venv" | "fq_chats"
    )
}

pub fn execute_code_tool(call: &ParsedToolCall, ctx: &mut ToolExecContext<'_>) -> ToolExecResult {
    let mut res = ToolExecResult {
        output: String::new(),
        summary: String::new(),
        ok: true,
        diff: None,
        plan_changed: false,
        shell_exit_code: None,
    };

    let args = &call.arguments;
    let proj_root = Path::new(&ctx.project.root_path);

    match call.name.as_str() {
        "list_dir" => {
            let path_str = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            match resolve_project_path(proj_root, path_str, true) {
                Ok(p) => {
                    let mut out = Vec::new();
                    if p.is_dir() {
                        if let Ok(entries) = fs::read_dir(&p) {
                            for entry in entries.flatten() {
                                let name = entry.file_name().to_string_lossy().to_string();
                                if is_ignored_dir_name(&name) {
                                    continue;
                                }
                                let is_dir = if entry.path().is_dir() { "/" } else { "" };
                                out.push(format!("{}{}", name, is_dir));
                                if out.len() >= 200 {
                                    break;
                                }
                            }
                        }
                    }
                    out.sort();
                    res.output = out.join("\n");
                    res.summary = format!("{} ({} поз.)", path_str, out.len());
                }
                Err(e) => {
                    res.ok = false;
                    res.output = e.to_string();
                    res.summary = "Ошибка list_dir".to_string();
                }
            }
        }
        "read_file" => {
            let path_str = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let start_line = args.get("start_line").and_then(|v| v.as_i64()).unwrap_or(1).max(1);
            let end_line = args.get("end_line").and_then(|v| v.as_i64()).unwrap_or(start_line + 299);

            match resolve_project_path(proj_root, path_str, true) {
                Ok(p) => {
                    if let Ok(content) = fs::read_to_string(&p) {
                        let total_lines = content.lines().count();
                        let mut out = vec![format!("# {} (total {} lines)", path_str, total_lines)];
                        let mut count = 0usize;
                        for (i, line) in content.lines().enumerate() {
                            let l_num = i as i64 + 1;
                            if l_num >= start_line && l_num <= end_line {
                                out.push(format!("L{}: {}", l_num, line));
                                count += 1;
                                if count >= 300 {
                                    break;
                                }
                            }
                        }
                        res.output = out.join("\n");
                        res.summary = format!("{} ({} строк)", path_str, count);
                    } else {
                        res.ok = false;
                        res.output = format!("File not found or unreadable: {}", path_str);
                        res.summary = "Ошибка read_file".to_string();
                    }
                }
                Err(e) => {
                    res.ok = false;
                    res.output = e.to_string();
                    res.summary = "Ошибка пути".to_string();
                }
            }
        }
        "search_code" => {
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let glob = args.get("glob").and_then(|v| v.as_str()).unwrap_or("").trim().trim_start_matches('*');
            let q_lower = query.to_lowercase();

            let mut hits = Vec::new();
            if proj_root.is_dir() && !q_lower.is_empty() {
                let mut stack = vec![proj_root.to_path_buf()];
                while let Some(dir) = stack.pop() {
                    if let Ok(entries) = fs::read_dir(&dir) {
                        for entry in entries.flatten() {
                            let path = entry.path();
                            let fname = entry.file_name().to_string_lossy().to_string();
                            if path.is_dir() {
                                if !is_ignored_dir_name(&fname) {
                                    stack.push(path);
                                }
                                continue;
                            }
                            if let Ok(meta) = entry.metadata() {
                                if meta.len() > 1_000_000 {
                                    continue;
                                }
                            }
                            if !glob.is_empty() {
                                let p_str = path.to_string_lossy().to_lowercase();
                                if !p_str.contains(&glob.to_lowercase()) {
                                    continue;
                                }
                            }
                            if let Ok(content) = fs::read_to_string(&path) {
                                let rel = path.strip_prefix(proj_root).unwrap_or(&path).display().to_string();
                                for (i, line) in content.lines().enumerate() {
                                    if line.to_lowercase().contains(&q_lower) {
                                        hits.push(format!("{}:L{}: {}", rel, i + 1, line.trim()));
                                        if hits.len() >= 40 {
                                            break;
                                        }
                                    }
                                }
                            }
                            if hits.len() >= 40 {
                                break;
                            }
                        }
                    }
                    if hits.len() >= 40 {
                        break;
                    }
                }
            }
            res.output = if hits.is_empty() { "No matches found.".to_string() } else { hits.join("\n") };
            res.summary = format!("Поиск «{}»: {} совп.", query, hits.len());
        }
        "edit_file" => {
            if ctx.plan_only {
                res.ok = false;
                res.output = "Error: edit_file is disabled in Plan mode. Switch to Code mode first.".to_string();
                res.summary = "Заблокировано (Plan mode)".to_string();
                return res;
            }
            let path_str = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let search = args.get("target").or_else(|| args.get("search")).and_then(|v| v.as_str()).unwrap_or("");
            let replace = args.get("replacement").or_else(|| args.get("replace")).and_then(|v| v.as_str()).unwrap_or("");
            if search.is_empty() {
                res.ok = false;
                res.output = "Error: empty target string.".to_string();
                res.summary = "Пустой target".to_string();
                return res;
            }

            match resolve_project_path(proj_root, path_str, ctx.full_access) {
                Ok(p) => {
                    if let Ok(content) = fs::read_to_string(&p) {
                        let count = content.matches(search).count();
                        if count == 1 {
                            let new_content = content.replace(search, replace);
                            match ctx.checkpoint.backup_before_write(&p, path_str) {
                                Err(e) => {
                                    res.ok = false;
                                    res.output = e.to_string();
                                    res.summary = "Ошибка чекпоинта".to_string();
                                }
                                Ok(_) => {
                                    let diff = compute_compact_diff(path_str, &content, &new_content);
                                    if let Err(e) = fs::write(&p, &new_content) {
                                        res.ok = false;
                                        res.output = e.to_string();
                                        res.summary = "Ошибка записи".to_string();
                                    } else {
                                        ctx.checkpoint.record_diff(diff.clone());
                                        res.output = format!("Edited {} (+{}/-{})\n{}", path_str, diff.added, diff.removed, diff.diff);
                                        res.summary = format!("Изменён {} (+{}/-{})", path_str, diff.added, diff.removed);
                                        res.diff = Some(diff);
                                    }
                                }
                            }
                        } else {
                            res.ok = false;
                            res.output = format!("Error: expected exactly 1 match for target, found {}. Provide more surrounding context.", count);
                            res.summary = format!("Совпадений: {}", count);
                        }
                    } else {
                        res.ok = false;
                        res.output = format!("File not found: {}", path_str);
                        res.summary = "Файл не найден".to_string();
                    }
                }
                Err(e) => {
                    res.ok = false;
                    res.output = e.to_string();
                    res.summary = "Доступ запрещён".to_string();
                }
            }
        }
        "write_file" => {
            if ctx.plan_only {
                res.ok = false;
                res.output = "Error: write_file is disabled in Plan mode.".to_string();
                res.summary = "Заблокировано (Plan mode)".to_string();
                return res;
            }
            let path_str = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let content_owned: String = match args.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(v @ Value::Object(_)) | Some(v @ Value::Array(_)) => {
                    serde_json::to_string_pretty(v).unwrap_or_default()
                }
                Some(Value::Null) | None => String::new(),
                Some(other) => other.to_string(),
            };
            let content = content_owned.as_str();

            match resolve_project_path(proj_root, path_str, ctx.full_access) {
                Ok(p) => {
                    if let Some(parent) = p.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    let old_content = fs::read_to_string(&p).unwrap_or_default();
                    match ctx.checkpoint.backup_before_write(&p, path_str) {
                        Err(e) => {
                            res.ok = false;
                            res.output = e.to_string();
                            res.summary = "Ошибка чекпоинта".to_string();
                        }
                        Ok(was_new) => {
                            let mut diff = compute_compact_diff(path_str, &old_content, content);
                            diff.was_new = was_new;
                            if let Err(e) = fs::write(&p, content) {
                                res.ok = false;
                                res.output = e.to_string();
                                res.summary = "Ошибка записи".to_string();
                            } else {
                                ctx.checkpoint.record_diff(diff.clone());
                                res.output = format!("Wrote {} (+{}/-{})", path_str, diff.added, diff.removed);
                                res.summary = format!("Записан {} (+{}/-{})", path_str, diff.added, diff.removed);
                                res.diff = Some(diff);
                            }
                        }
                    }
                }
                Err(e) => {
                    res.ok = false;
                    res.output = e.to_string();
                    res.summary = "Доступ запрещён".to_string();
                }
            }
        }
        "run_shell" => {
            if ctx.plan_only {
                res.ok = false;
                res.output = "Error: run_shell is disabled in Plan mode.".to_string();
                res.summary = "Заблокировано (Plan mode)".to_string();
                return res;
            }
            let cmd = args.get("command").or_else(|| args.get("cmd")).and_then(|v| v.as_str()).unwrap_or("");
            let timeout = args.get("timeout_sec").and_then(|v| v.as_u64()).unwrap_or(60);

            let (code, out) = run_verify_command(&ctx.project.root_path, cmd, timeout);
            res.shell_exit_code = Some(code);
            res.output = out;
            res.ok = code == 0;
            res.summary = format!("exit={}", code);
        }
        "code_wiki_read" => {
            let scope = args.get("scope").and_then(|v| v.as_str()).unwrap_or("project");
            let page = args.get("page").or_else(|| args.get("key")).and_then(|v| v.as_str()).unwrap_or("code_map");
            let r = if scope.eq_ignore_ascii_case("global") {
                ctx.wiki.read_global_page(page)
            } else {
                ctx.projects.read_project_wiki(&ctx.project.id, page)
            };
            match r {
                Ok(val) => {
                    res.output = val;
                    res.summary = format!("Wiki {}/{}", scope, page);
                }
                Err(e) => {
                    res.ok = false;
                    res.output = e.to_string();
                    res.summary = "Страница не найдена".to_string();
                }
            }
        }
        "code_wiki_write" => {
            if ctx.plan_only {
                res.ok = false;
                res.output = "Error: code_wiki_write is disabled in Plan mode.".to_string();
                res.summary = "Заблокировано (Plan mode)".to_string();
                return res;
            }
            let scope = args.get("scope").and_then(|v| v.as_str()).unwrap_or("project");
            let page = args.get("page").or_else(|| args.get("key")).and_then(|v| v.as_str()).unwrap_or("notes");
            let content = args.get("content").or_else(|| args.get("value")).and_then(|v| v.as_str()).unwrap_or("");
            let r = if scope.eq_ignore_ascii_case("global") {
                ctx.wiki.write_global_page(page, content)
            } else {
                ctx.projects.write_project_wiki(&ctx.project.id, page, content)
            };
            match r {
                Ok(()) => {
                    res.output = format!("Saved wiki {}/{} ({} chars)", scope, page, content.len());
                    res.summary = format!("Записана вики {}/{}", scope, page);
                }
                Err(e) => {
                    res.ok = false;
                    res.output = e.to_string();
                    res.summary = "Ошибка записи вики".to_string();
                }
            }
        }
        "skill_load" => {
            let name = args.get("name").and_then(|v| v.as_str()).unwrap_or("");
            match ctx.wiki.read_skill(name) {
                Ok(txt) => {
                    res.output = txt;
                    res.summary = format!("Скилл {}", name);
                }
                Err(e) => {
                    res.ok = false;
                    res.output = e.to_string();
                    res.summary = "Скилл не найден".to_string();
                }
            }
        }
        "plan_update" => {
            let steps_val = args.get("steps");
            let parsed = if let Some(v) = steps_val {
                if let Some(s) = v.as_str() {
                    serde_json::from_str::<Value>(s).ok()
                } else {
                    Some(v.clone())
                }
            } else {
                None
            };
            if let Some(Value::Array(arr)) = parsed {
                let mut new_plan = Vec::new();
                for item in arr {
                    if let Some(s) = item.as_str() {
                        let mut t = s.trim().to_string();
                        let mut status = "pending".to_string();
                        let lower = t.to_ascii_lowercase();
                        for (tag, st) in [
                            ("[done]", "done"),
                            ("[x]", "done"),
                            ("[in_progress]", "in_progress"),
                            ("[in-progress]", "in_progress"),
                            ("[failed]", "failed"),
                            ("[pending]", "pending"),
                        ] {
                            if let Some(pos) = lower.find(tag) {
                                status = st.to_string();
                                let mut cleaned = String::new();
                                cleaned.push_str(&t[..pos]);
                                cleaned.push_str(&t[pos + tag.len()..]);
                                t = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
                                break;
                            }
                        }
                        if !t.is_empty() {
                            new_plan.push(PlanStep {
                                title: t,
                                status,
                                detail: String::new(),
                            });
                        }
                    } else if let Some(obj) = item.as_object() {
                        let title = obj
                            .get("title")
                            .or_else(|| obj.get("step"))
                            .or_else(|| obj.get("name"))
                            .or_else(|| obj.get("task"))
                            .or_else(|| obj.get("description"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        let status = obj
                            .get("status")
                            .and_then(|v| v.as_str())
                            .unwrap_or("pending")
                            .to_string();
                        let detail = obj
                            .get("detail")
                            .or_else(|| obj.get("details"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        if !title.is_empty() {
                            new_plan.push(PlanStep { title, status, detail });
                        }
                    }
                }
                if new_plan.is_empty() {
                    res.ok = false;
                    res.output = "Error: `steps` produced 0 valid steps. Pass an array of objects with `{\"title\": \"...\", \"status\": \"pending\"}`.".to_string();
                    res.summary = "План пуст (0 шагов)".to_string();
                } else {
                    *ctx.plan = new_plan;
                    res.plan_changed = true;
                    res.output = format!("Plan updated ({} steps).", ctx.plan.len());
                    res.summary = format!("План: {} шагов", ctx.plan.len());
                }
            } else {
                res.ok = false;
                res.output = "Error: `steps` must be a JSON array of {title, status, detail?}.".to_string();
                res.summary = "Ошибка формата плана".to_string();
            }
        }
        "web_search" | "fetch_url" => {
            if ctx.web_mode == WebMode::Off {
                res.ok = false;
                res.output = "Error: Web access is disabled (Web OFF).".to_string();
                res.summary = "Web отключён".to_string();
            } else {
                let (out, summary) = execute_builtin_web_tool(call, ctx.web_mode);
                res.output = out;
                res.summary = summary;
            }
        }
        other => {
            res.ok = false;
            res.output = format!("Unknown tool: {}", other);
            res.summary = format!("Неизвестный тул: {}", other);
        }
    }

    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code_wiki::make_id;
    use serde_json::Map;

    #[test]
    fn test_resolve_project_path_guards() {
        let root = std::env::temp_dir().join(make_id("fq_tools_guard"));
        let _ = fs::create_dir_all(&root);
        assert!(resolve_project_path(&root, "src/main.rs", false).is_ok());
        assert!(resolve_project_path(&root, "../escape.txt", false).is_err());
        assert!(resolve_project_path(&root, "../escape.txt", true).is_ok());
        assert!(resolve_project_path(&root, "fq_chats/secret.json", true).is_err());
        assert!(resolve_project_path(&root, "../fq_chats/secret.json", true).is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_is_dangerous_command() {
        assert!(is_dangerous_command("rm -rf /").is_some());
        assert!(is_dangerous_command("Remove-Item -Recurse C:\\Windows").is_some());
        assert!(is_dangerous_command("Get-Content fq_chats\\abc.json").is_some());
        assert!(is_dangerous_command("cargo test --lib").is_none());
    }

    #[test]
    fn test_edit_write_and_checkpoint_rollback() {
        let base = std::env::temp_dir().join(make_id("fq_tools_e2e"));
        let proj_root = base.join("repo");
        let _ = fs::create_dir_all(&proj_root);
        let sample = proj_root.join("calc.py");
        fs::write(&sample, "def add(a, b):\n    return a - b\n").unwrap();

        let wiki = CodeWikiStore::new(base.join("code_wiki")).unwrap();
        let projects = CodeProjectStore::new(base.join("projects")).unwrap();
        let proj = projects
            .create_project("demo", &proj_root.display().to_string(), "python -m unittest", false)
            .unwrap();
        let proj_dir = projects.project_dir(&proj.id);

        let mut cp = CheckpointStore::begin(&proj_dir, "test_turn").unwrap();
        let cp_id = cp.id().to_string();
        let mut plan = Vec::new();
        {
            let mut ctx = ToolExecContext {
                project: &proj,
                projects: &projects,
                wiki: &wiki,
                checkpoint: &mut cp,
                plan: &mut plan,
                plan_only: false,
                web_mode: WebMode::Off,
                full_access: false,
            };

            let mut r_args = Map::new();
            r_args.insert("path".into(), json!("calc.py"));
            let r = execute_code_tool(&ParsedToolCall { id: "1".into(), name: "read_file".into(), arguments: r_args }, &mut ctx);
            assert!(r.ok && r.output.contains("L1: def add(a, b):"));

            let mut e_args = Map::new();
            e_args.insert("path".into(), json!("calc.py"));
            e_args.insert("target".into(), json!("return a - b"));
            e_args.insert("replacement".into(), json!("return a + b"));
            let e = execute_code_tool(&ParsedToolCall { id: "2".into(), name: "edit_file".into(), arguments: e_args }, &mut ctx);
            assert!(e.ok && e.diff.is_some());

            let mut w_args = Map::new();
            w_args.insert("path".into(), json!("extra.txt"));
            w_args.insert("content".into(), json!("hello\n"));
            let w = execute_code_tool(&ParsedToolCall { id: "3".into(), name: "write_file".into(), arguments: w_args }, &mut ctx);
            assert!(w.ok && proj_root.join("extra.txt").exists());
        }
        let meta = cp.finalize().unwrap().expect("checkpoint created");
        assert_eq!(meta.files.len(), 2);
        assert_eq!(fs::read_to_string(&sample).unwrap(), "def add(a, b):\n    return a + b\n");

        let restored = CheckpointStore::rollback(&proj_dir, &cp_id).unwrap();
        assert_eq!(restored.len(), 2);
        assert_eq!(fs::read_to_string(&sample).unwrap(), "def add(a, b):\n    return a - b\n");
        assert!(!proj_root.join("extra.txt").exists());
        let _ = fs::remove_dir_all(&base);
    }
}
