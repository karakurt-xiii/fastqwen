use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const IM_START: &str = concat!("<|im_", "start|>");
const IM_END: &str = concat!("<|im_", "end|>");
const THINK_OPEN: &str = concat!("<", "think>");
const THINK_CLOSE: &str = concat!("</", "think>");

// ── Types ────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PcElement {
    pub id: usize,
    #[serde(default, rename = "ref")]
    pub dom_ref: Option<String>,
    pub name: String,
    pub role: String,
    #[serde(default)]
    pub href: Option<String>,
    pub cx: i32,
    pub cy: i32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PcCaptureMeta {
    pub screen_w: i32,
    pub screen_h: i32,
    #[serde(default)]
    pub active_window: String,
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub page_url: String,
    #[serde(default)]
    pub body_preview: String,
    #[serde(default)]
    pub screen_b64: String,
    #[serde(default)]
    pub elements: Vec<PcElement>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PcDecision {
    #[serde(default)]
    pub thought: String,
    #[serde(default)]
    pub intent: String,
    #[serde(default)]
    pub memory: String,
    #[serde(default)]
    pub actions: Vec<Value>,
    #[serde(default)]
    pub done: bool,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub pause_for_user: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PcStepHistory {
    pub step: usize,
    pub active_window: String,
    pub thought: String,
    pub action_log: Vec<String>,
}

// ── System prompt ────────────────────────────────────────────────────────────

pub fn pc_system_prompt() -> &'static str {
    "You are Qwen 4 Computer Use — a visual agent that controls a Windows PC.\n\
     \n\
     You see a live annotated screenshot with Set-of-Mark numbered badges [1]..[N] \
     overlaid on interactive elements, plus a compact element list.\n\
     \n\
     RESPONSE FORMAT — return ONLY a single valid JSON object, no markdown, no prose:\n\
     {\"thought\": \"short Russian note\", \"actions\": [...], \"done\": false, \
     \"summary\": \"\", \"pause_for_user\": null}\n\
     \n\
     ACTIONS (batch 1–5 per turn):\n\
     • click(id)          — click numbered element\n\
     • double_click(id)   — double-click element\n\
     • right_click(id)    — right-click element\n\
     • click_xy(x, y)     — click at coordinates 0..1000 (for unlabeled/canvas areas)\n\
     • type(text)         — type text into focused field\n\
     • key(key)           — press a single key\n\
     • hotkey(keys)       — press key combo, e.g. \"ctrl+c\"\n\
     • scroll(direction)  — scroll up/down\n\
     • open_url(url)      — open URL in browser\n\
     • open_app(name)     — launch application\n\
     • wait(ms)           — wait milliseconds\n\
     • write_note(text)   — write a note for the user\n\
     \n\
     RULES:\n\
     • Use click(id) for numbered elements; click_xy(x,y) for unlabeled areas.\n\
     • If a login screen, 2FA, QR code, or CAPTCHA appears — NEVER guess passwords \
     or CAPTCHAs. Set \"pause_for_user\": \"Опиши что нужно сделать пользователю\" \
     and \"actions\": [].\n\
     • When the goal is achieved, set \"done\": true and write a concise \"summary\".\n\
     • Keep \"thought\" brief (one sentence in Russian)."
}

// ── Prompt builder ───────────────────────────────────────────────────────────

pub fn pc_ocr_system_prompt() -> &'static str {
    "You are FastQwen PC — a fast hybrid Windows + Browser automation agent powered by Qwen 4 35B.\n\
On every step you receive EITHER:\n\
- Chrome DOM mode (`chrome_cdp`): exact page URL, full `bodyPreview` text (including scrolled content!), and interactive DOM `refs` (`e1..eN` with links `-> href`).\n\
- Desktop OCR+UIA mode (`ocr_uia`): all visible text lines and clickable icon controls `[1]..[N]`.\n\
Respond with ONLY a single valid JSON object (no markdown, no prose):\n\
{\"thought\": \"краткая мысль по-русски\", \"intent\": \"короткое действие для HUD\", \"memory\": \"краткие заметки/прогресс между шагами (опц.)\", \"actions\": [...], \"done\": false, \"summary\": \"\", \"pause_for_user\": null}\n\
Available actions (batch 1-5 actions per step for speed!):\n\
- {\"type\": \"click\", \"ref\": \"e12\"} or {\"type\": \"click\", \"id\": 5}  (clicks DOM ref in Chrome or element [id] on Desktop)\n\
- {\"type\": \"double_click\", \"id\": 5} / {\"type\": \"right_click\", \"id\": 5}\n\
- {\"type\": \"click_xy\", \"x\": 500, \"y\": 500}  (arbitrary 0..1000 screen point anywhere!)\n\
- {\"type\": \"type\", \"ref\": \"e5\", \"text\": \"кофейня Косшы\", \"enter\": true}  (or omit `ref` to type into focused field)\n\
- {\"type\": \"scroll_to\", \"ref\": \"e18\"}  (scrolls DOM element into view)\n\
- {\"type\": \"scroll\", \"dir\": \"down\", \"amount\": 600, \"id\": 12}  (scrolls over element [id] or page)\n\
- {\"type\": \"key\", \"key\": \"enter\"} / {\"type\": \"hotkey\", \"keys\": [\"ctrl\", \"a\"]}\n\
- {\"type\": \"open_url\", \"url\": \"https://2gis.kz\"}  (opens in Chrome CDP browser automatically)\n\
- {\"type\": \"open_app\", \"app\": \"notepad\"} / {\"type\": \"wait\", \"sec\": 1.2}\n\
- {\"type\": \"write_note\", \"path\": \"Desktop/notes.md\", \"content\": \"...\", \"append\": false}\n\
Rules:\n\
- In Chrome CDP mode, use `ref` (e.g. `\"e12\"`) for exact 100%-accurate clicks & typing, and inspect `bodyPreview` + `href` links immediately without unnecessary clicks/scrolls!\n\
- Outside Chrome, click elements by their `[id]` (or `click_xy` for unlabelled canvas points).\n\
- As soon as you have all requested information, save files via `write_note` and set `\"done\": true` with a clear `\"summary\"`.\n\
- On multi-item research tasks, keep collected items in `\"memory\"` (or save incrementally with `write_note(..., \"append\": true)`), and use `open_url(\"https://www.google.com/search?q=...\")` directly when web verification is needed.\n\
- If `[WARN: Screen did not change]` appears, NEVER repeat the same click/scroll — pick a DIFFERENT ref/id, scroll a panel, or use `open_url`.\n\
- If login / 2FA / QR / CAPTCHA blocks progress, set `\"pause_for_user\": \"Что нужно сделать\"` and `\"actions\": []`."
}

pub fn build_pc_ocr_step_prompt(
    task: &str,
    history: &[PcStepHistory],
    memory: &str,
    meta: &PcCaptureMeta,
    screen_unchanged: bool,
    thinking: bool,
) -> String {
    let mut prompt = format!(
        "{}system\n{}{}\n",
        IM_START,
        pc_ocr_system_prompt(),
        IM_END
    );
    prompt.push_str(&format!("{}user\nЗадача: {}\n", IM_START, task));
    if !memory.trim().is_empty() {
        let mem: String = memory.trim().chars().take(600).collect();
        prompt.push_str(&format!("\nПамять (заметки):\n{}\n", mem));
    }
    if !history.is_empty() {
        prompt.push_str("\nПоследние шаги:\n");
        let start = history.len().saturating_sub(4);
        for h in &history[start..] {
            prompt.push_str(&format!(
                "Шаг {}: {} -> {}\n",
                h.step,
                h.thought,
                h.action_log.join(", ")
            ));
        }
    }
    if screen_unchanged {
        prompt.push_str("\n[WARN: Screen did NOT change after your last action! DO NOT repeat the same click/scroll — pick a DIFFERENT ref/id, scroll a different panel, or use open_url.]\n");
    }
    if meta.mode == "chrome_cdp" {
        prompt.push_str(&format!(
            "\nРежим: Chrome DOM (CDP)\nОкно: {}\nURL: {}\n",
            meta.active_window, meta.page_url
        ));
        if !meta.body_preview.is_empty() {
            prompt.push_str("\nТекст страницы:\n");
            let bp: String = meta.body_preview.chars().take(750).collect();
            prompt.push_str(&bp);
            prompt.push('\n');
        }
        prompt.push_str("\nЭлементы (DOM refs + UIA):\n");
        for el in meta.elements.iter().take(48) {
            if let Some(ref r) = el.dom_ref {
                if let Some(ref href) = el.href {
                    prompt.push_str(&format!("[{}] {} \"{}\" -> {}\n", r, el.role, el.name, href));
                } else {
                    prompt.push_str(&format!("[{}] {} \"{}\"\n", r, el.role, el.name));
                }
            } else {
                prompt.push_str(&format!("[{}] {} \"{}\"\n", el.id, el.role, el.name));
            }
        }
    } else {
        prompt.push_str(&format!(
            "\nРежим: WinRT OCR + UIA\nОкно: {} ({}x{})\nВидимый текст и элементы на экране:\n",
            meta.active_window, meta.screen_w, meta.screen_h
        ));
        for el in meta.elements.iter().take(60) {
            prompt.push_str(&format!("[{}] {} \"{}\"\n", el.id, el.role, el.name));
        }
    }
    prompt.push_str(&format!("{}\n", IM_END));
    if thinking {
        prompt.push_str(&format!("{}assistant\n{}\n", IM_START, THINK_OPEN));
    } else {
        prompt.push_str(&format!(
            "{}assistant\n{}\n\n{}\n\n",
            IM_START, THINK_OPEN, THINK_CLOSE
        ));
    }
    prompt
}

pub fn pc_text_system_prompt() -> &'static str {
    "You are FastQwen PC — an intelligent Windows automation brain (Qwen 4 35B) paired with a fast visual grounding eye (Holo-3.1-4B).\n\
On every step you receive a concise text report of what is currently on the user's screen.\n\
Respond with ONLY a single valid JSON object (no markdown, no prose):\n\
{\"thought\": \"краткая мысль по-русски\", \"actions\": [...], \"done\": false, \"summary\": \"\", \"pause_for_user\": null}\n\
Available actions (you can batch 1-4 actions per step!):\n\
- {\"type\": \"click_target\", \"target\": \"точное описание кнопки/поля на экране, например: поле поиска в 2ГИС\"}\n\
- {\"type\": \"type\", \"text\": \"текст для ввода\", \"enter\": true}\n\
- {\"type\": \"key\", \"key\": \"enter\"}\n\
- {\"type\": \"hotkey\", \"keys\": [\"ctrl\", \"l\"]}\n\
- {\"type\": \"scroll\", \"dir\": \"down\", \"amount\": 600}\n\
- {\"type\": \"open_url\", \"url\": \"https://2gis.kz\"}\n\
- {\"type\": \"open_app\", \"app\": \"notepad\"}\n\
- {\"type\": \"wait\", \"sec\": 1.5}\n\
- {\"type\": \"write_note\", \"path\": \"Desktop/notes.md\", \"content\": \"...\", \"append\": false}\n\
Rules:\n\
- To click any UI element, ALWAYS use `click_target` with a clear visual description (Holo-3.1-4B will ground it to exact pixels!).\n\
- To save notes/results to a file, ALWAYS use `write_note` directly (never right-click Desktop!).\n\
- If a login form, 2FA, QR code, or CAPTCHA blocks progress, set `\"pause_for_user\": \"Что нужно сделать\"` and `\"actions\": []`.\n\
- When the user's goal is achieved, set `\"done\": true` and write a clear Russian `\"summary\"`."
}

pub fn build_pc_text_step_prompt(
    task: &str,
    history: &[PcStepHistory],
    active_window: &str,
    screen_desc: &str,
    thinking: bool,
) -> String {
    let mut prompt = format!(
        "{}system\n{}{}\n",
        IM_START,
        pc_text_system_prompt(),
        IM_END
    );
    prompt.push_str(&format!("{}user\nЗадача: {}\n", IM_START, task));
    if !history.is_empty() {
        prompt.push_str("\nИстория шагов:\n");
        let start = history.len().saturating_sub(12);
        for h in &history[start..] {
            prompt.push_str(&format!(
                "Шаг {}: окно=\"{}\" | {} | действия: {}\n",
                h.step,
                h.active_window,
                h.thought,
                h.action_log.join(", ")
            ));
        }
    }
    prompt.push_str(&format!(
        "\nТекущее окно: {}\nЧто сейчас на экране (от Holo-3.1-4B):\n{}\n{}\n",
        active_window, screen_desc, IM_END
    ));
    if thinking {
        prompt.push_str(&format!("{}assistant\n{}\n", IM_START, THINK_OPEN));
    } else {
        prompt.push_str(&format!(
            "{}assistant\n{}\n\n{}\n\n",
            IM_START, THINK_OPEN, THINK_CLOSE
        ));
    }
    prompt
}

pub fn build_pc_step_prompt(
    task: &str,
    history: &[PcStepHistory],
    meta: &PcCaptureMeta,
    n_vis_tokens: usize,
    thinking: bool,
) -> String {
    let mut p = String::with_capacity(4096);

    // System turn
    p.push_str(IM_START);
    p.push_str("system\n");
    p.push_str(pc_system_prompt());
    p.push_str(IM_END);
    p.push('\n');

    // User turn: task + compact history + current screenshot
    p.push_str(IM_START);
    p.push_str("user\n");
    p.push_str("Задача: ");
    p.push_str(task);
    p.push('\n');

    // Compact history — 1-line summaries, no vision tokens
    if !history.is_empty() {
        p.push_str("\n--- История шагов ---\n");
        for h in history {
            p.push_str(&format!(
                "Шаг {}: окно=\"{}\" думал: \"{}\" действия: [{}]\n",
                h.step,
                h.active_window,
                h.thought,
                h.action_log.join(", ")
            ));
        }
        p.push_str("--- Конец истории ---\n");
    }

    // Current step: vision block (Sliding Vision — only this step has image tokens)
    p.push('\n');
    p.push_str(&"<|vision_start|>".repeat(1));
    for _ in 0..n_vis_tokens {
        p.push_str("<|image_pad|>");
    }
    p.push_str("<|vision_end|>");
    p.push('\n');

    // Element list (up to 50)
    p.push_str(&format!(
        "Активное окно: {}\n",
        meta.active_window
    ));
    p.push_str(&format!(
        "Разрешение: {}x{}\n",
        meta.screen_w, meta.screen_h
    ));
    p.push_str("Элементы:\n");
    for el in meta.elements.iter().take(50) {
        p.push_str(&format!(
            "[{}] {}: {}\n",
            el.id, el.name, el.role
        ));
    }
    p.push_str(IM_END);
    p.push('\n');

    // Assistant turn opener
    p.push_str(IM_START);
    p.push_str("assistant\n");
    p.push_str(THINK_OPEN);
    p.push('\n');
    if !thinking {
        p.push('\n');
        p.push_str(THINK_CLOSE);
        p.push('\n');
        p.push('\n');
    }

    p
}

// ── Decision parser ──────────────────────────────────────────────────────────

pub fn parse_pc_decision(raw: &str) -> Result<PcDecision> {
    let trimmed = raw.trim();

    // Strip markdown code fences if present
    let stripped = if trimmed.starts_with("```") {
        let mut lines = trimmed.lines();
        // skip opening fence (```json or ```)
        lines.next();
        let body: Vec<&str> = lines.collect();
        // remove closing fence if present
        let body = if body.last().map_or(false, |l| l.trim() == "```") {
            &body[..body.len() - 1]
        } else {
            &body[..]
        };
        body.join("\n")
    } else {
        trimmed.to_string()
    };

    // Extract first balanced {...} JSON object
    let json_str = extract_first_json_object(&stripped)
        .context("no JSON object found in model output")?;

    let decision: PcDecision =
        serde_json::from_str(&json_str).context("failed to deserialize PcDecision")?;

    Ok(decision)
}

fn extract_first_json_object(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape_next = false;

    for i in start..bytes.len() {
        let b = bytes[i];
        if escape_next {
            escape_next = false;
            continue;
        }
        match b {
            b'\\' if in_string => escape_next = true,
            b'"' => in_string = !in_string,
            b'{' if !in_string => depth += 1,
            b'}' if !in_string => {
                depth -= 1;
                if depth == 0 {
                    return Some(s[start..=i].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

// ── Logging ──────────────────────────────────────────────────────────────────

pub fn append_pc_log(line: &str) {
    let dir = Path::new("fq_pc_logs");
    if !dir.exists() {
        let _ = fs::create_dir_all(dir);
    }
    let path = dir.join("pc_agent.log");
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let _ = writeln!(f, "[{}] {}", ts, line);
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_plain_json() {
        let raw = r#"{"thought": "кликаю кнопку", "actions": [{"type":"click","id":1}], "done": false, "summary": "", "pause_for_user": null}"#;
        let d = parse_pc_decision(raw).unwrap();
        assert_eq!(d.thought, "кликаю кнопку");
        assert_eq!(d.actions.len(), 1);
        assert!(!d.done);
        assert!(d.pause_for_user.is_none());
    }

    #[test]
    fn test_parse_fenced_json() {
        let raw = "```json\n{\"thought\": \"тест\", \"actions\": [], \"done\": true, \"summary\": \"готово\", \"pause_for_user\": null}\n```";
        let d = parse_pc_decision(raw).unwrap();
        assert_eq!(d.thought, "тест");
        assert!(d.done);
        assert_eq!(d.summary, "готово");
    }

    #[test]
    fn test_parse_pause_for_user() {
        let raw = r#"{"thought": "нужен логин", "actions": [], "done": false, "summary": "", "pause_for_user": "Введите логин и пароль"}"#;
        let d = parse_pc_decision(raw).unwrap();
        assert_eq!(d.pause_for_user.as_deref(), Some("Введите логин и пароль"));
        assert!(d.actions.is_empty());
    }

    #[test]
    fn test_build_prompt_vis_tokens() {
        let meta = PcCaptureMeta {
            screen_w: 1920,
            screen_h: 1080,
            active_window: "Блокнот".into(),
            screen_b64: String::new(),
            elements: vec![PcElement {
                id: 1,
                name: "Кнопка".into(),
                role: "Button".into(),
                cx: 100,
                cy: 200,
                ..Default::default()
            }],
            ..Default::default()
        };
        let n = 5;
        let prompt = build_pc_step_prompt("открой файл", &[], &meta, n, true);

        // Count exact number of <|image|> tokens
        let count = prompt.matches("<|image_pad|>").count();
        assert_eq!(count, n, "expected {} image tokens, got {}", n, count);

        // Verify vision block structure
        assert!(prompt.contains("<|vision_start|>"));
        assert!(prompt.contains("<|vision_end|>"));
    }

    #[test]
    fn test_build_prompt_compact_history() {
        let meta = PcCaptureMeta {
            screen_w: 1920,
            screen_h: 1080,
            active_window: "Проводник".into(),
            ..Default::default()
        };
        let history = vec![
            PcStepHistory {
                step: 1,
                active_window: "Блокнот".into(),
                thought: "открыл меню".into(),
                action_log: vec!["click(3)".into()],
            },
            PcStepHistory {
                step: 2,
                active_window: "Блокнот".into(),
                thought: "выбрал файл".into(),
                action_log: vec!["click(7)".into(), "type(text)".into()],
            },
        ];
        let prompt = build_pc_step_prompt("сохрани файл", &history, &meta, 3, false);

        // History lines should be compact (1-line each)
        assert!(prompt.contains("Шаг 1: окно=\"Блокнот\""));
        assert!(prompt.contains("Шаг 2: окно=\"Блокнот\""));

        // Non-thinking mode should have empty think block
        assert!(prompt.contains(THINK_OPEN));
        assert!(prompt.contains(THINK_CLOSE));

        // Only current step has vision tokens
        let count = prompt.matches("<|image_pad|>").count();
        assert_eq!(count, 3);
    }

    #[test]
    fn test_build_prompt_thinking_mode() {
        let meta = PcCaptureMeta {
            screen_w: 800,
            screen_h: 600,
            ..Default::default()
        };
        let prompt_think = build_pc_step_prompt("тест", &[], &meta, 2, true);
        let prompt_no_think = build_pc_step_prompt("тест", &[], &meta, 2, false);

        // Thinking mode: ends with THINK_OPEN and no THINK_CLOSE
        assert!(prompt_think.ends_with(&format!("{}\n", THINK_OPEN)));
        assert!(!prompt_think.contains(THINK_CLOSE));

        // Non-thinking mode: has both open and close
        assert!(prompt_no_think.contains(THINK_OPEN));
        assert!(prompt_no_think.contains(THINK_CLOSE));
    }

    #[test]
    fn test_build_chrome_cdp_prompt_includes_refs_and_body_preview() {
        let meta = PcCaptureMeta {
            screen_w: 1920,
            screen_h: 1080,
            active_window: "Bastau Coffee — 2ГИС".into(),
            mode: "chrome_cdp".into(),
            page_url: "https://2gis.kz/koshy/firm/1".into(),
            body_preview: "Bastau Coffee\nУлица Лесная поляна, 20".into(),
            elements: vec![PcElement {
                id: 1,
                dom_ref: Some("e1".into()),
                name: "Instagram".into(),
                role: "a".into(),
                href: Some("https://instagram.com/bastau".into()),
                cx: 300,
                cy: 400,
            }],
            ..Default::default()
        };
        let prompt = build_pc_ocr_step_prompt("найди сайт", &[], "", &meta, false, false);
        assert!(prompt.contains("Chrome DOM (CDP)"));
        assert!(prompt.contains("https://2gis.kz/koshy/firm/1"));
        assert!(prompt.contains("Улица Лесная поляна, 20"));
        assert!(prompt.contains("[e1] a \"Instagram\" -> https://instagram.com/bastau"));
    }
}
