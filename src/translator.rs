use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const TRANSLATOR_HOST: &str = "127.0.0.1";
const TRANSLATOR_PORT: u16 = 8081;

/// Protect fenced code blocks, inline code, and LaTeX math from being mangled by the translator.
pub fn protect_code_and_math(input: &str) -> (String, Vec<String>) {
    let mut blocks: Vec<String> = Vec::new();
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut i = 0;

    while i < n {
        // 1. Fenced code block: ```...```
        if i + 2 < n && &bytes[i..i + 3] == b"```" {
            if let Some(rel_end) = input[i + 3..].find("```") {
                let end = i + 3 + rel_end + 3;
                let idx = blocks.len();
                blocks.push(input[i..end].to_string());
                out.push_str(&format!("[[FQ_CODE_{idx}]]"));
                i = end;
                continue;
            }
        }

        // 2. Display math: $$...$$
        if i + 1 < n && &bytes[i..i + 2] == b"$$" {
            if let Some(rel_end) = input[i + 2..].find("$$") {
                let end = i + 2 + rel_end + 2;
                let idx = blocks.len();
                blocks.push(input[i..end].to_string());
                out.push_str(&format!("[[FQ_CODE_{idx}]]"));
                i = end;
                continue;
            }
        }

        // 3. Inline code: `...` (single line)
        if bytes[i] == b'`' {
            if let Some(rel_end) = input[i + 1..].find('`') {
                let slice = &input[i + 1..i + 1 + rel_end];
                if !slice.contains('\n') {
                    let end = i + 1 + rel_end + 1;
                    let idx = blocks.len();
                    blocks.push(input[i..end].to_string());
                    out.push_str(&format!("[[FQ_CODE_{idx}]]"));
                    i = end;
                    continue;
                }
            }
        }

        // 4. Inline math: $...$
        if bytes[i] == b'$' && i + 1 < n && !bytes[i + 1].is_ascii_whitespace() && bytes[i + 1] != b'$' {
            if let Some(rel_end) = input[i + 1..].find('$') {
                let inner = &input[i + 1..i + 1 + rel_end];
                if !inner.is_empty()
                    && !inner.contains('\n')
                    && !inner.ends_with(char::is_whitespace)
                    && !inner.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',')
                {
                    let end = i + 1 + rel_end + 1;
                    let idx = blocks.len();
                    blocks.push(input[i..end].to_string());
                    out.push_str(&format!("[[FQ_CODE_{idx}]]"));
                    i = end;
                    continue;
                }
            }
        }

        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    (out, blocks)
}

/// Restore protected code/math blocks into translated text.
pub fn restore_code_and_math(translated: &str, blocks: &[String]) -> String {
    let mut res = translated.to_string();
    for (idx, block) in blocks.iter().enumerate() {
        let exact = format!("[[FQ_CODE_{idx}]]");
        if res.contains(&exact) {
            res = res.replace(&exact, block);
            continue;
        }
        let spaced = format!("[[ FQ_CODE_{idx} ]]");
        if res.contains(&spaced) {
            res = res.replace(&spaced, block);
        }
    }
    res
}

pub struct TranslatorClient {
    base_dir: PathBuf,
    child: Arc<Mutex<Option<Child>>>,
}

impl TranslatorClient {
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            base_dir: base_dir.into(),
            child: Arc::new(Mutex::new(None)),
        }
    }

    fn server_exe(&self) -> PathBuf {
        self.base_dir.join("translator").join("llama-server.exe")
    }

    fn find_model(&self) -> Option<PathBuf> {
        let models_dir = self.base_dir.join("translator").join("models");
        if let Ok(rd) = std::fs::read_dir(&models_dir) {
            let mut ggufs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("gguf"))
                .collect();
            // Prefer Gemma-4-E4B first
            ggufs.sort_by_key(|p| {
                let name = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
                if name.contains("gemma-4-e4b") { 0 } else { 1 }
            });
            if let Some(first) = ggufs.into_iter().next() {
                return Some(first);
            }
        }
        None
    }

    pub fn is_available(&self) -> bool {
        self.server_exe().exists() && self.find_model().is_some()
    }

    fn health_ok(&self) -> bool {
        let addr = format!("{TRANSLATOR_HOST}:{TRANSLATOR_PORT}");
        let Ok(mut s) = TcpStream::connect_timeout(
            &addr.parse().unwrap(),
            Duration::from_millis(300),
        ) else {
            return false;
        };
        let _ = s.set_read_timeout(Some(Duration::from_millis(600)));
        let req = format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        if s.write_all(req.as_bytes()).is_err() {
            return false;
        }
        let mut buf = [0u8; 256];
        let n = s.read(&mut buf).unwrap_or(0);
        let head = String::from_utf8_lossy(&buf[..n]);
        head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
    }

    /// Start GPU-accelerated llama-server (with PLE/token_embd in RAM so active 4B layers fit in ~2.6 GB VRAM).
    pub fn ensure_running(&self) -> Result<()> {
        if self.health_ok() {
            return Ok(());
        }

        let exe = self.server_exe();
        if !exe.exists() {
            return Err(anyhow!(
                "Translator binary not found at {}. Run `python tools/setup_translator.py`.",
                exe.display()
            ));
        }
        let model = self.find_model().ok_or_else(|| {
            anyhow!("No translator .gguf model found in translator/models/. Run `python tools/setup_translator.py`.")
        })?;

        let mut guard = self.child.lock().unwrap();
        if self.health_ok() {
            return Ok(());
        }

        if let Some(ref mut ch) = *guard {
            if let Ok(Some(_)) = ch.try_wait() {
                *guard = None;
            }
        }

        if guard.is_none() {
            eprintln!(
                "[translator] Starting GPU llama-server on {}:{} with {}",
                TRANSLATOR_HOST,
                TRANSLATOR_PORT,
                model.file_name().unwrap_or_default().to_string_lossy()
            );
            let mut cmd = Command::new(&exe);
            cmd.args([
                "-m",
                &model.to_string_lossy(),
                "--host",
                TRANSLATOR_HOST,
                "--port",
                &TRANSLATOR_PORT.to_string(),
                "-ngl",
                "99",
                "-ot",
                ".*per_layer.*=CPU",
                "-ot",
                "token_embd=CPU",
                "--threads",
                "6",
                "--ctx-size",
                "4096",
                "--flash-attn",
                "on",
                "--reasoning-budget",
                "0",
                "--log-disable",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }

            let child = cmd
                .spawn()
                .with_context(|| format!("Failed to spawn {}", exe.display()))?;
            *guard = Some(child);
        }
        drop(guard);

        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if self.health_ok() {
                eprintln!("[translator] GPU translator ready on {}:{}", TRANSLATOR_HOST, TRANSLATOR_PORT);
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(150));
        }

        Err(anyhow!("Translator server failed to become healthy within 30s"))
    }

    /// Stop llama-server cleanly so 100% of its VRAM is immediately freed for Qwen 4's hot-expert cache.
    pub fn stop(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(ref mut ch) = *guard {
                let _ = ch.kill();
                let _ = ch.wait();
            }
            *guard = None;
        }
        // Brief settle for Windows WDDM to reclaim VRAM pages
        std::thread::sleep(Duration::from_millis(60));
    }

    fn call_translate_stream<F>(&self, prompt: &str, mut on_token: F) -> Result<String>
    where
        F: FnMut(&str),
    {
        self.ensure_running()?;
        let addr = format!("{TRANSLATOR_HOST}:{TRANSLATOR_PORT}");
        let body_str = json!({
            "model": "translator",
            "messages": [
                { "role": "user", "content": prompt }
            ],
            "temperature": 0.2,
            "top_p": 0.85,
            "repeat_penalty": 1.05,
            "max_tokens": 3072,
            "stream": true,
            "chat_template_kwargs": { "enable_thinking": false }
        })
        .to_string();

        let mut s = TcpStream::connect(&addr).context("Failed to connect to translator server")?;
        s.set_read_timeout(Some(Duration::from_secs(120)))?;
        let http_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body_str.len(),
            body_str
        );
        s.write_all(http_req.as_bytes())?;
        s.flush()?;

        let mut reader = BufReader::new(s);
        // Skip HTTP headers
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
        }

        let mut full = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if let Some(data) = trimmed.strip_prefix("data:") {
                let payload = data.trim();
                if payload == "[DONE]" {
                    break;
                }
                if let Ok(v) = serde_json::from_str::<Value>(payload) {
                    if let Some(delta) = v["choices"][0]["delta"]["content"].as_str() {
                        if !delta.is_empty() {
                            full.push_str(delta);
                            on_token(&full);
                        }
                    }
                }
            }
        }

        let res = full.trim().to_string();
        if res.is_empty() {
            return Err(anyhow!("Translator returned empty stream"));
        }
        Ok(res)
    }

    pub fn translate_ru_to_en(&self, text: &str) -> Result<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let (protected, blocks) = protect_code_and_math(trimmed);
        let prompt = format!(
            "Translate the following Russian text into natural, idiomatic English. Preserve all markdown formatting and keep every [[FQ_CODE_N]] placeholder completely unchanged. Output ONLY the English translation with no commentary.\n\n{}",
            protected
        );
        let translated = self.call_translate_stream(&prompt, |_| {})?;
        Ok(restore_code_and_math(&translated, &blocks))
    }

    /// Translate full English response into literary Russian in one full-context pass with live streaming!
    pub fn translate_en_to_ru_stream<F>(&self, text: &str, mut on_progress: F) -> Result<String>
    where
        F: FnMut(&str),
    {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let (protected, blocks) = protect_code_and_math(trimmed);
        let prompt = format!(
            "Ты — профессиональный литературный переводчик с английского на русский (уровень художественного издательства).\n\
Правила:\n\
1. НИКОГДА не переводи идиомы и метафоры дословно (никакой кальки с английского синтаксиса).\n\
2. Строго следи за родом, падежами и согласованием прилагательных с существительными в русском языке.\n\
3. Сохраняй стиль, чёрный юмор, интонацию, markdown-разметку и все плейсхолдеры [[FQ_CODE_N]] без изменений.\n\
4. Выведи ТОЛЬКО готовый русский перевод, без комментариев.\n\n\
Примеры правильного перевода:\n\
EN: He didn't want them to have it too sweet. And the elves, who had seen everything and forgotten nothing, understood at once.\n\
RU (плохо, калька): Он не хочет, чтобы они были слишком сладкими. И эльфы, видевшие всё и забывшие ни единого, поняли сразу.\n\
RU (хорошо, живой русский): Он не хотел, чтобы жизнь казалась им мёдом. А эльфы, которые повидали всякое и ничего не забывали, всё поняли с полуслова.\n\n\
EN: Inside sat a small brass funnel that hadn't been polished since some tsar's reign.\n\
RU (хорошо, правильный род): Внутри лежала маленькая латунная воронка, которую не чистили со времён какого-то царя.\n\n\
Теперь переведи следующий текст:\n\n{}",
            protected
        );
        let mut last_emit = Instant::now();
        let translated = self.call_translate_stream(&prompt, |so_far| {
            if last_emit.elapsed() >= Duration::from_millis(80) {
                on_progress(&restore_code_and_math(so_far, &blocks));
                last_emit = Instant::now();
            }
        })?;
        let final_ru = restore_code_and_math(&translated, &blocks);
        on_progress(&final_ru);
        Ok(final_ru)
    }
}

impl Drop for TranslatorClient {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_protect_and_restore_code_and_math() {
        let src = "Here is Rust:\n```rust\nfn main() { println!(\"hi\"); }\n```\nInline `x + 1` and math $a^2 + b^2 = c^2$ plus $$\\int_0^1 x dx$$ and price $100.";
        let (prot, blocks) = protect_code_and_math(src);
        assert_eq!(blocks.len(), 4);
        assert!(prot.contains("[[FQ_CODE_0]]"));
        assert!(prot.contains("[[FQ_CODE_1]]"));
        assert!(prot.contains("[[FQ_CODE_2]]"));
        assert!(prot.contains("[[FQ_CODE_3]]"));
        assert!(prot.contains("$100."));
        let restored = restore_code_and_math(&prot, &blocks);
        assert_eq!(restored, src);
    }

    #[test]
    fn test_restore_with_spaces() {
        let blocks = vec!["`foo()`".to_string()];
        let out = restore_code_and_math("Вызови [[ FQ_CODE_0 ]] сейчас.", &blocks);
        assert_eq!(out, "Вызови `foo()` сейчас.");
    }
}
