use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::io::{Read, Write};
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

        // 4. Inline math: $...$ (avoid matching currency like "$100" by requiring closing $ on same line and non-space after opening $)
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
        // Fallback for minor spacing inserted by translator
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
        let preferred = [
            "HY-MT1.5-1.8B-Q4_K_M.gguf",
            "translategemma-4b-it.Q4_K_M.gguf",
        ];
        for name in preferred {
            let p = models_dir.join(name);
            if p.exists() {
                return Some(p);
            }
        }
        if let Ok(rd) = std::fs::read_dir(&models_dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) == Some("gguf") {
                    return Some(p);
                }
            }
        }
        None
    }

    pub fn is_available(&self) -> bool {
        self.server_exe().exists() && self.find_model().is_some()
    }

    pub fn model_name(&self) -> Option<String> {
        self.find_model()
            .and_then(|p| p.file_name().map(|s| s.to_string_lossy().to_string()))
    }

    fn health_ok(&self) -> bool {
        let addr = format!("{TRANSLATOR_HOST}:{TRANSLATOR_PORT}");
        let Ok(mut s) = TcpStream::connect_timeout(
            &addr.parse().unwrap(),
            Duration::from_millis(400),
        ) else {
            return false;
        };
        let _ = s.set_read_timeout(Some(Duration::from_millis(800)));
        let req = format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        if s.write_all(req.as_bytes()).is_err() {
            return false;
        }
        let mut buf = [0u8; 256];
        let n = s.read(&mut buf).unwrap_or(0);
        let head = String::from_utf8_lossy(&buf[..n]);
        head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
    }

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
        // Double-check after acquiring lock
        if self.health_ok() {
            return Ok(());
        }

        // Clean up any exited child
        if let Some(ref mut ch) = *guard {
            if let Ok(Some(_)) = ch.try_wait() {
                *guard = None;
            }
        }

        if guard.is_none() {
            eprintln!(
                "[translator] Starting CPU-only llama-server on {}:{} with {}",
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
                "--device",
                "none",
                "--n-gpu-layers",
                "0",
                "--threads",
                "6",
                "--ctx-size",
                "4096",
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
                eprintln!("[translator] Ready on {}:{}", TRANSLATOR_HOST, TRANSLATOR_PORT);
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(250));
        }

        Err(anyhow!("Translator server failed to become healthy within 30s"))
    }

    fn call_translate(&self, prompt: &str) -> Result<String> {
        self.ensure_running()?;
        let addr = format!("{TRANSLATOR_HOST}:{TRANSLATOR_PORT}");
        let body_str = json!({
            "model": "translator",
            "messages": [
                { "role": "user", "content": prompt }
            ],
            "temperature": 0.1,
            "top_p": 0.9,
            "max_tokens": 2048,
            "stream": false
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

        let mut raw = Vec::new();
        s.read_to_end(&mut raw)?;
        let raw_str = String::from_utf8_lossy(&raw);
        let body_part = raw_str
            .split_once("\r\n\r\n")
            .map(|(_, b)| b)
            .unwrap_or(&raw_str);
        let resp: Value = serde_json::from_str(body_part.trim())
            .with_context(|| format!("Failed to parse translator JSON: {}", &body_part[..body_part.len().min(200)]))?;

        let text = resp["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .trim()
            .to_string();
        if text.is_empty() {
            return Err(anyhow!("Translator returned empty response"));
        }
        Ok(text)
    }

    pub fn translate_ru_to_en(&self, text: &str) -> Result<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let (protected, blocks) = protect_code_and_math(trimmed);
        let prompt = format!(
            "Translate the following segment into English, without additional explanation. Preserve all markdown formatting and keep every [[FQ_CODE_N]] placeholder completely unchanged.\n\n{}",
            protected
        );
        let translated = self.call_translate(&prompt)?;
        Ok(restore_code_and_math(&translated, &blocks))
    }

    pub fn translate_en_to_ru(&self, text: &str) -> Result<String> {
        self.translate_en_to_ru_stream(text, |_| {})
    }

    /// Translate long English text paragraph-by-paragraph so long outputs never hit timeouts
    /// or max_tokens, invoking `on_progress` with the accumulated Russian text after each chunk.
    pub fn translate_en_to_ru_stream<F>(&self, text: &str, mut on_progress: F) -> Result<String>
    where
        F: FnMut(&str),
    {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let (protected, blocks) = protect_code_and_math(trimmed);

        // Group paragraphs into chunks of ~900 chars each for fast, reliable CPU translation
        let mut chunks: Vec<String> = Vec::new();
        let mut cur = String::new();
        for para in protected.split("\n\n") {
            let p = para.trim();
            if p.is_empty() {
                continue;
            }
            if !cur.is_empty() && cur.len() + p.len() + 2 > 900 {
                chunks.push(std::mem::take(&mut cur));
            }
            if !cur.is_empty() {
                cur.push_str("\n\n");
            }
            cur.push_str(p);
        }
        if !cur.is_empty() {
            chunks.push(cur);
        }

        let mut out_parts: Vec<String> = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let prompt = format!(
                "Translate the following segment into Russian, without additional explanation. Preserve the tone, humor, markdown formatting, headings, lists, and keep every [[FQ_CODE_N]] placeholder completely unchanged.\n\n{}",
                chunk
            );
            let translated = self.call_translate(&prompt)?;
            out_parts.push(restore_code_and_math(&translated, &blocks));
            let joined = out_parts.join("\n\n");
            on_progress(&joined);
        }

        Ok(out_parts.join("\n\n"))
    }
}

impl Drop for TranslatorClient {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(ref mut ch) = *guard {
                let _ = ch.kill();
            }
        }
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
