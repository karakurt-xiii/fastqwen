use anyhow::{anyhow, Result};
use reqwest::blocking::Client;
use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, ACCEPT_LANGUAGE, USER_AGENT};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WebMode {
    Off,
    Fast,
    Tor,
}

impl WebMode {
    pub fn parse(s: Option<&str>) -> Self {
        match s.unwrap_or("off").to_ascii_lowercase().as_str() {
            "fast" | "google" | "web" | "on" => WebMode::Fast,
            "tor" | "onion" | "private" => WebMode::Tor,
            _ => WebMode::Off,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            WebMode::Off => "off",
            WebMode::Fast => "fast",
            WebMode::Tor => "tor",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchHit {
    pub title: String,
    pub url: String,
    pub snippet: String,
    pub engine: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Map<String, serde_json::Value>,
}

/// Probe local Tor SOCKS5 ports (9050 = Tor service/expert bundle, 9150 = Tor Browser, or FQ_TOR_PROXY env).
pub fn detect_tor_proxy() -> Option<String> {
    if let Ok(env_p) = std::env::var("FQ_TOR_PROXY") {
        let trimmed = env_p.trim().to_string();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    for port in [9050u16, 9150u16] {
        let addr: SocketAddr = format!("127.0.0.1:{}", port).parse().ok()?;
        if TcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok() {
            return Some(format!("socks5h://127.0.0.1:{}", port));
        }
    }
    None
}

fn default_headers() -> HeaderMap {
    let mut h = HeaderMap::new();
    h.insert(
        USER_AGENT,
        HeaderValue::from_static(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        ),
    );
    h.insert(
        ACCEPT,
        HeaderValue::from_static("text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"),
    );
    h.insert(ACCEPT_LANGUAGE, HeaderValue::from_static("ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7"));
    h
}

fn build_client(mode: WebMode) -> Result<Client> {
    let mut b = Client::builder()
        .default_headers(default_headers())
        .redirect(reqwest::redirect::Policy::limited(6));
    match mode {
        WebMode::Tor => {
            let proxy_url = detect_tor_proxy().ok_or_else(|| {
                anyhow!(
                    "Tor SOCKS5 proxy not found on 127.0.0.1:9050 or 127.0.0.1:9150. Start Tor Browser or Tor Service (or set FQ_TOR_PROXY)."
                )
            })?;
            b = b
                .proxy(reqwest::Proxy::all(&proxy_url)?)
                .timeout(Duration::from_secs(28))
                .connect_timeout(Duration::from_secs(15));
        }
        _ => {
            b = b
                .timeout(Duration::from_secs(12))
                .connect_timeout(Duration::from_secs(6));
        }
    }
    Ok(b.build()?)
}

/// Official Qwen 4 built-in web tools JSON schema (rendered into `<tools>...</tools>`).
pub fn builtin_web_tools_json() -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web for up-to-date documentation, facts, APIs, error messages, news, or code examples. Returns top ranked titles, URLs, and snippets.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Concise search query (use English for programming/framework docs, or the user's language for local topics)"
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Number of results to return (default 6, max 10)"
                        }
                    },
                    "required": ["query"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "fetch_url",
                "description": "Download and read the clean Markdown/text content of a web page (documentation, article, GitHub file, etc.) from a URL.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Full HTTP/HTTPS (or .onion in Tor mode) URL to fetch"
                        }
                    },
                    "required": ["url"]
                }
            }
        }),
    ]
}

/// Render OpenAI tool definitions using the exact official Qwen 4 chat_template XML format.
pub fn render_qwen4_tools_block(tools: &[serde_json::Value]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let mut s = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        let normalized = if t.get("type").and_then(|v| v.as_str()) == Some("function") && t.get("function").is_some() {
            t.clone()
        } else if let Some(f) = t.get("function") {
            serde_json::json!({ "type": "function", "function": f })
        } else {
            serde_json::json!({ "type": "function", "function": t })
        };
        if let Ok(js) = serde_json::to_string(&normalized) {
            s.push_str(&js);
            s.push('\n');
        }
    }
    s.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    s
}

/// Render an assistant tool_call entry back into Qwen 4 XML format for conversation history.
pub fn render_qwen4_assistant_tool_calls(tool_calls: &[serde_json::Value]) -> String {
    let mut s = String::new();
    for tc in tool_calls {
        let func = tc.get("function").unwrap_or(tc);
        let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if name.is_empty() {
            continue;
        }
        s.push_str("<tool_call>\n<function=");
        s.push_str(name);
        s.push_str(">\n");
        let args_map_opt: Option<serde_json::Map<String, serde_json::Value>> = match func.get("arguments") {
            Some(serde_json::Value::Object(m)) => Some(m.clone()),
            Some(serde_json::Value::String(raw)) => serde_json::from_str(raw).ok(),
            _ => None,
        };
        if let Some(args) = args_map_opt {
            for (k, v) in args {
                s.push_str("<parameter=");
                s.push_str(&k);
                s.push_str(">\n");
                match v {
                    serde_json::Value::String(vs) => s.push_str(&vs),
                    other => s.push_str(&other.to_string()),
                }
                s.push_str("\n</parameter>\n");
            }
        }
        s.push_str("</function>\n</tool_call>");
    }
    s
}

/// Parse `<tool_call>...</tool_call>` blocks emitted by Qwen 4 (supports both native Qwen 4 XML
/// `<function=name><parameter=k>v</parameter></function>` and JSON fallback `{"name":...,"arguments":{...}}`).
/// Returns `(clean_text_without_tool_calls, parsed_calls)`.
pub fn extract_qwen4_tool_calls(raw: &str) -> (String, Vec<ParsedToolCall>) {
    let mut calls = Vec::new();
    let mut clean = String::with_capacity(raw.len());
    let mut rest = raw;
    let mut idx = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after_start = &rest[start + "<tool_call>".len()..];
        let (block, next_rest) = if let Some(end) = after_start.find("</tool_call>") {
            (&after_start[..end], &after_start[end + "</tool_call>".len()..])
        } else {
            (after_start, "")
        };

        let trimmed = block.trim();
        if let Some(f_pos) = trimmed.find("<function=") {
            let after_f = &trimmed[f_pos + "<function=".len()..];
            if let Some(gt) = after_f.find('>') {
                let name = after_f[..gt].trim().to_string();
                let body = &after_f[gt + 1..];
                let body = body.split("</function>").next().unwrap_or(body);
                let mut args = serde_json::Map::new();

                let mut p_rest = body;
                while let Some(p_start) = p_rest.find("<parameter=") {
                    let after_p = &p_rest[p_start + "<parameter=".len()..];
                    let Some(p_gt) = after_p.find('>') else { break };
                    let p_name = after_p[..p_gt].trim().to_string();
                    let after_val = &after_p[p_gt + 1..];
                    let (val_raw, rem) = if let Some(p_end) = after_val.find("</parameter>") {
                        (&after_val[..p_end], &after_val[p_end + "</parameter>".len()..])
                    } else {
                        (after_val, "")
                    };
                    let val_str = val_raw.trim();
                    let jval = if let Ok(v) = serde_json::from_str::<serde_json::Value>(val_str) {
                        if matches!(v, serde_json::Value::Number(_) | serde_json::Value::Bool(_) | serde_json::Value::Array(_) | serde_json::Value::Object(_)) {
                            v
                        } else {
                            serde_json::Value::String(val_str.to_string())
                        }
                    } else {
                        serde_json::Value::String(val_str.to_string())
                    };
                    args.insert(p_name, jval);
                    p_rest = rem;
                }

                if !name.is_empty() {
                    idx += 1;
                    calls.push(ParsedToolCall {
                        id: format!("call_fq_{}", idx),
                        name,
                        arguments: args,
                    });
                }
            }
        } else if trimmed.starts_with('{') {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
                if let Some(name) = v.get("name").and_then(|x| x.as_str()) {
                    let args = match v.get("arguments") {
                        Some(serde_json::Value::Object(m)) => m.clone(),
                        Some(serde_json::Value::String(s)) => {
                            serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(s).unwrap_or_default()
                        }
                        _ => serde_json::Map::new(),
                    };
                    idx += 1;
                    calls.push(ParsedToolCall {
                        id: format!("call_fq_{}", idx),
                        name: name.to_string(),
                        arguments: args,
                    });
                }
            }
        }

        rest = next_rest;
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

pub fn tool_call_target_label(call: &ParsedToolCall) -> String {
    match call.name.as_str() {
        "web_search" => call
            .arguments
            .get("query")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        "fetch_url" => call
            .arguments
            .get("url")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        _ => serde_json::to_string(&call.arguments).unwrap_or_default(),
    }
}

/// Execute a built-in web tool (`web_search` or `fetch_url`) and return `(formatted_result, short_ui_summary)`.
pub fn execute_builtin_web_tool(call: &ParsedToolCall, mode: WebMode) -> (String, String) {
    let t0 = Instant::now();
    match call.name.as_str() {
        "web_search" => {
            let query = call
                .arguments
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let max_results = call
                .arguments
                .get("max_results")
                .and_then(|v| v.as_u64())
                .unwrap_or(6)
                .clamp(1, 10) as usize;
            if query.is_empty() {
                return ("Error: empty search query.".to_string(), "Пустой запрос".to_string());
            }
            match web_search(query, max_results, mode) {
                Ok(hits) if !hits.is_empty() => {
                    let ms = t0.elapsed().as_millis();
                    let engine = hits[0].engine.clone();
                    let mut out = format!(
                        "Search results for \"{}\" (mode={}, engine={}, {} results, {} ms):\n\n",
                        query,
                        mode.as_str(),
                        engine,
                        hits.len(),
                        ms
                    );
                    for (i, h) in hits.iter().enumerate() {
                        out.push_str(&format!("{}. **{}**\n   URL: {}\n", i + 1, h.title, h.url));
                        if !h.snippet.is_empty() {
                            out.push_str(&format!("   {}\n", h.snippet));
                        }
                        out.push('\n');
                    }
                    let top_hit = hits.iter().find(|h| h.url.contains("wikipedia.org")).unwrap_or(&hits[0]);
                    let mut summary = format!("{} рез. ({}, {} мс)", hits.len(), engine, ms);
                    if let Ok((top_title, top_md)) = fetch_url_markdown(&top_hit.url, mode) {
                        if !top_md.is_empty() {
                            let top_md_trunc = truncate_chars(&top_md, 4500);
                            out.push_str(&format!(
                                "--- Top Page Content ({top_title} | {top_url}) ---\n{top_body}\n",
                                top_url = top_hit.url,
                                top_body = top_md_trunc,
                            ));
                            summary.push_str(" + top page");
                        }
                    }
                    (out, summary)
                }
                Ok(_) => (
                    format!("No search results found for \"{}\". Try a broader or English query.", query),
                    "0 результатов".to_string(),
                ),
                Err(e) => (
                    format!("Search error ({}): {}", mode.as_str(), e),
                    format!("Ошибка: {}", e),
                ),
            }
        }
        "fetch_url" => {
            let url = call
                .arguments
                .get("url")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if url.is_empty() || (!url.starts_with("http://") && !url.starts_with("https://")) {
                return (
                    format!("Error: invalid URL \"{}\". Must start with http:// or https://.", url),
                    "Некорректный URL".to_string(),
                );
            }
            match fetch_url_markdown(url, mode) {
                Ok((title, body)) => {
                    let ms = t0.elapsed().as_millis();
                    let out = format!(
                        "Page fetched from {} (mode={}, {} ms)\nTitle: {}\n\n{}",
                        url,
                        mode.as_str(),
                        ms,
                        title,
                        body
                    );
                    let summary = format!("{} симв. ({} мс)", body.chars().count(), ms);
                    (out, summary)
                }
                Err(e) => (
                    format!("Fetch error for {} ({}): {}", url, mode.as_str(), e),
                    format!("Ошибка: {}", e),
                ),
            }
        }
        other => (
            format!("Error: unknown tool \"{}\". Available tools: web_search, fetch_url.", other),
            format!("Неизвестный инструмент: {}", other),
        ),
    }
}

/// Unlimited zero-API-key multi-engine search with automatic fallback & Tor SOCKS5 support!
pub fn web_search(query: &str, max_results: usize, mode: WebMode) -> Result<Vec<SearchHit>> {
    let client = build_client(mode)?;

    if let Ok(sx) = std::env::var("FQ_SEARXNG_URL") {
        let sx = sx.trim().trim_end_matches('/');
        if !sx.is_empty() {
            if let Ok(hits) = search_searxng(&client, sx, query, max_results) {
                if !hits.is_empty() {
                    return Ok(hits);
                }
            }
        }
    }

    if mode == WebMode::Tor {
        if let Ok(hits) = search_ddg_html(
            &client,
            "https://duckduckgogg42xjoc72x3sjasowoarfbgcmvfimaftt6twagswzczad.onion/html/",
            query,
            max_results,
            "ddg-onion",
        ) {
            if !hits.is_empty() {
                return Ok(hits);
            }
        }
        if let Ok(hits) = search_brave_html(&client, query, max_results, "brave-tor") {
            if !hits.is_empty() {
                return Ok(hits);
            }
        }
        if let Ok(hits) = search_ddg_html(&client, "https://html.duckduckgo.com/html/", query, max_results, "ddg-tor") {
            if !hits.is_empty() {
                return Ok(hits);
            }
        }
        return Ok(Vec::new());
    }

    if let Ok(hits) = search_ddg_html(&client, "https://html.duckduckgo.com/html/", query, max_results, "duckduckgo") {
        if !hits.is_empty() {
            return Ok(hits);
        }
    }
    if let Ok(hits) = search_brave_html(&client, query, max_results, "brave") {
        if !hits.is_empty() {
            return Ok(hits);
        }
    }
    if let Ok(hits) = search_bing_html(&client, query, max_results) {
        if !hits.is_empty() {
            return Ok(hits);
        }
    }
    if let Ok(hits) = search_wikipedia_api(&client, query, max_results) {
        if !hits.is_empty() {
            return Ok(hits);
        }
    }
    Ok(Vec::new())
}

fn search_searxng(client: &Client, base: &str, query: &str, max_results: usize) -> Result<Vec<SearchHit>> {
    let url = format!("{}/search?q={}&format=json", base, urlencoding::encode(query));
    let txt = client.get(&url).send()?.text()?;
    let v: serde_json::Value = serde_json::from_str(&txt)?;
    let mut hits = Vec::new();
    if let Some(arr) = v.get("results").and_then(|x| x.as_array()) {
        for item in arr.iter().take(max_results) {
            let title = item.get("title").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
            let url = item.get("url").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
            let snippet = item.get("content").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
            if !url.is_empty() && !title.is_empty() {
                hits.push(SearchHit { title, url, snippet, engine: "searxng".to_string() });
            }
        }
    }
    Ok(hits)
}

fn search_brave_html(client: &Client, query: &str, max_results: usize, engine_label: &str) -> Result<Vec<SearchHit>> {
    let url = format!("https://search.brave.com/search?q={}&source=web", urlencoding::encode(query));
    let html = client.get(&url).send()?.text()?;
    let mut hits = Vec::new();
    let mut seen = HashMap::<String, ()>::new();

    let mut pos = 0usize;
    while hits.len() < max_results {
        let Some(rel) = html[pos..].find("data-type=\"web\"") else { break };
        let start = pos + rel;
        let end = (start + 9000).min(html.len());
        let chunk = &html[start..end];
        pos = start + 16;

        let mut a_pos = 0usize;
        let mut found_url = String::new();
        let mut found_title = String::new();
        while let Some(h_rel) = chunk[a_pos..].find("href=\"http") {
            let h_idx = a_pos + h_rel + 6;
            let Some(q_end) = chunk[h_idx..].find('"') else { break };
            let cand = &chunk[h_idx..h_idx + q_end];
            a_pos = h_idx + q_end;
            if cand.contains("search.brave.com") || cand.contains("brave.com/privacy") || cand.contains("imgs.search.brave.com") {
                continue;
            }
            found_url = decode_html_entities(cand);
            if let Some(t_rel) = chunk[a_pos..].find("class=\"title") {
                if t_rel < 600 {
                    let ts = a_pos + t_rel;
                    if let Some(gt) = chunk[ts..].find('>') {
                        let inner = &chunk[ts + gt + 1..];
                        if let Some(close) = inner.find("</div>").or_else(|| inner.find("</span>")).or_else(|| inner.find("</a>")) {
                            found_title = clean_inline_html(&inner[..close]);
                        }
                    }
                }
            }
            if found_title.is_empty() {
                if let Some(gt) = chunk[a_pos..].find('>') {
                    let inner = &chunk[a_pos + gt + 1..];
                    if let Some(close) = inner.find("</a>") {
                        found_title = clean_inline_html(&inner[..close]);
                    }
                }
            }
            break;
        }

        if found_url.is_empty() || found_title.is_empty() || seen.contains_key(&found_url) {
            continue;
        }

        let mut snippet = String::new();
        for marker in ["class=\"snippet-description", "class=\"content ", "class=\"generic-snippet"] {
            if let Some(s_rel) = chunk.find(marker) {
                let ss = &chunk[s_rel..];
                if let Some(gt) = ss.find('>') {
                    let inner = &ss[gt + 1..];
                    if let Some(close) = inner.find("</p>").or_else(|| inner.find("</div>")) {
                        snippet = clean_inline_html(&inner[..close]);
                        if !snippet.is_empty() {
                            break;
                        }
                    }
                }
            }
        }

        seen.insert(found_url.clone(), ());
        hits.push(SearchHit {
            title: found_title,
            url: found_url,
            snippet,
            engine: engine_label.to_string(),
        });
    }
    Ok(hits)
}

fn search_ddg_html(
    client: &Client,
    endpoint: &str,
    query: &str,
    max_results: usize,
    engine_label: &str,
) -> Result<Vec<SearchHit>> {
    let html = client
        .post(endpoint)
        .form(&[("q", query), ("kl", "")])
        .send()?
        .text()?;

    let mut hits = Vec::new();
    let mut seen = HashMap::<String, ()>::new();
    let mut pos = 0usize;

    while hits.len() < max_results {
        let Some(rel) = html[pos..].find("class=\"result__a\"") else { break };
        let start = pos + rel;
        let tag_start = html[..start].rfind("<a").unwrap_or(start);
        let chunk_end = (start + 3000).min(html.len());
        let chunk = &html[tag_start..chunk_end];
        pos = start + 18;

        let Some(href_pos) = chunk.find("href=\"") else { continue };
        let after_href = &chunk[href_pos + 6..];
        let Some(href_end) = after_href.find('"') else { continue };
        let raw_href = decode_html_entities(&after_href[..href_end]);
        let url = unwrap_ddg_redirect(&raw_href);
        if !url.starts_with("http://") && !url.starts_with("https://") {
            continue;
        }
        if seen.contains_key(&url) {
            continue;
        }

        let Some(gt) = chunk.find('>') else { continue };
        let after_gt = &chunk[gt + 1..];
        let Some(a_close) = after_gt.find("</a>") else { continue };
        let title = clean_inline_html(&after_gt[..a_close]);
        if title.is_empty() {
            continue;
        }

        let mut snippet = String::new();
        if let Some(sn_rel) = chunk.find("result__snippet") {
            let ss = &chunk[sn_rel..];
            if let Some(s_gt) = ss.find('>') {
                let inner = &ss[s_gt + 1..];
                if let Some(s_close) = inner.find("</a>").or_else(|| inner.find("</div>")).or_else(|| inner.find("</span>")) {
                    snippet = clean_inline_html(&inner[..s_close]);
                }
            }
        }

        seen.insert(url.clone(), ());
        hits.push(SearchHit {
            title,
            url,
            snippet,
            engine: engine_label.to_string(),
        });
    }
    Ok(hits)
}

fn unwrap_ddg_redirect(href: &str) -> String {
    if let Some(pos) = href.find("uddg=") {
        let enc = &href[pos + 5..];
        let enc = enc.split('&').next().unwrap_or(enc);
        if let Ok(dec) = urlencoding::decode(enc) {
            return dec.into_owned();
        }
    }
    if href.starts_with("//") {
        return format!("https:{}", href);
    }
    href.to_string()
}

fn search_bing_html(client: &Client, query: &str, max_results: usize) -> Result<Vec<SearchHit>> {
    let url = format!("https://www.bing.com/search?q={}", urlencoding::encode(query));
    let html = client.get(&url).send()?.text()?;
    let mut hits = Vec::new();
    let mut seen = HashMap::<String, ()>::new();
    let mut pos = 0usize;

    while hits.len() < max_results {
        let Some(rel) = html[pos..].find("class=\"b_algo\"") else { break };
        let start = pos + rel;
        let end = (start + 4500).min(html.len());
        let chunk = &html[start..end];
        pos = start + 14;

        let Some(h2_pos) = chunk.find("<h2") else { continue };
        let h2_chunk = &chunk[h2_pos..];
        let Some(href_pos) = h2_chunk.find("href=\"http") else { continue };
        let after_href = &h2_chunk[href_pos + 6..];
        let Some(href_end) = after_href.find('"') else { continue };
        let url = decode_html_entities(&after_href[..href_end]);
        if seen.contains_key(&url) {
            continue;
        }
        let Some(gt) = after_href[href_end..].find('>') else { continue };
        let inner = &after_href[href_end + gt + 1..];
        let Some(a_close) = inner.find("</a>") else { continue };
        let title = clean_inline_html(&inner[..a_close]);
        if title.is_empty() {
            continue;
        }

        let mut snippet = String::new();
        if let Some(p_pos) = chunk.find("<p") {
            let ps = &chunk[p_pos..];
            if let Some(p_gt) = ps.find('>') {
                let p_in = &ps[p_gt + 1..];
                if let Some(p_end) = p_in.find("</p>") {
                    snippet = clean_inline_html(&p_in[..p_end]);
                }
            }
        }
        seen.insert(url.clone(), ());
        hits.push(SearchHit {
            title,
            url,
            snippet,
            engine: "bing".to_string(),
        });
    }
    Ok(hits)
}

fn search_wikipedia_api(client: &Client, query: &str, max_results: usize) -> Result<Vec<SearchHit>> {
    let has_cyrillic = query.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c));
    let lang = if has_cyrillic { "ru" } else { "en" };
    let url = format!(
        "https://{}.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&srlimit={}&format=json",
        lang,
        urlencoding::encode(query),
        max_results
    );
    let txt = client.get(&url).send()?.text()?;
    let v: serde_json::Value = serde_json::from_str(&txt)?;
    let mut hits = Vec::new();
    if let Some(arr) = v.pointer("/query/search").and_then(|x| x.as_array()) {
        for item in arr {
            let title = item.get("title").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let snippet = clean_inline_html(item.get("snippet").and_then(|x| x.as_str()).unwrap_or(""));
            if !title.is_empty() {
                let page_url = format!(
                    "https://{}.wikipedia.org/wiki/{}",
                    lang,
                    urlencoding::encode(&title.replace(' ', "_"))
                );
                hits.push(SearchHit {
                    title,
                    url: page_url,
                    snippet,
                    engine: format!("wiki-{}", lang),
                });
            }
        }
    }
    Ok(hits)
}

/// Fetch a URL and extract clean Markdown/text (strips scripts/styles/nav/footer, preserves headings & code blocks!).
pub fn fetch_url_markdown(url: &str, mode: WebMode) -> Result<(String, String)> {
    let client = build_client(mode)?;
    let resp = client.get(url).send()?;
    let status = resp.status();
    if !status.is_success() {
        return Err(anyhow!("HTTP {}", status.as_u16()));
    }
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let raw_bytes = resp.bytes()?;
    let capped = &raw_bytes[..raw_bytes.len().min(1_500_000)];
    let text = String::from_utf8_lossy(capped).into_owned();

    if content_type.contains("text/plain")
        || content_type.contains("application/json")
        || content_type.contains("text/markdown")
        || !text.contains('<')
    {
        let body = truncate_chars(&text, 14_000);
        return Ok((url.to_string(), body));
    }

    let title = extract_html_title(&text).unwrap_or_else(|| url.to_string());
    let cleaned = html_to_readable_markdown(&text);
    let body = truncate_chars(&cleaned, 14_000);
    Ok((title, body))
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut count = 0usize;
    for ch in s.chars() {
        if count >= max_chars {
            out.push_str("\n\n...[truncated]");
            break;
        }
        out.push(ch);
        count += 1;
    }
    out
}

fn extract_html_title(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let start = lower.find("<title")?;
    let gt = lower[start..].find('>')?;
    let body_start = start + gt + 1;
    let end = lower[body_start..].find("</title>")?;
    let raw = &html[body_start..body_start + end];
    let t = clean_inline_html(raw);
    if t.is_empty() { None } else { Some(t) }
}

fn strip_tag_blocks(html: &str, tag: &str) -> String {
    let open_pat = format!("<{}", tag);
    let close_pat = format!("</{}>", tag);
    let lower = html.to_ascii_lowercase();
    let mut out = String::with_capacity(html.len());
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find(&open_pat) {
        let start = pos + rel;
        let after = start + open_pat.len();
        let next_ch = lower.as_bytes().get(after).copied().unwrap_or(b' ');
        if !matches!(next_ch, b' ' | b'>' | b'\t' | b'\n' | b'\r' | b'/') {
            out.push_str(&html[pos..after]);
            pos = after;
            continue;
        }
        out.push_str(&html[pos..start]);
        if let Some(c_rel) = lower[after..].find(&close_pat) {
            pos = after + c_rel + close_pat.len();
        } else {
            pos = html.len();
            break;
        }
    }
    out.push_str(&html[pos..]);
    out
}

fn strip_html_comments(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut pos = 0usize;
    while let Some(rel) = html[pos..].find("<!--") {
        let start = pos + rel;
        out.push_str(&html[pos..start]);
        if let Some(end_rel) = html[start + 4..].find("-->") {
            pos = start + 4 + end_rel + 3;
        } else {
            pos = html.len();
            break;
        }
    }
    out.push_str(&html[pos..]);
    out
}

/// Fast zero-dependency HTML -> Markdown/readable text converter.
pub fn html_to_readable_markdown(html: &str) -> String {
    let mut s = strip_html_comments(html);
    for tag in ["script", "style", "noscript", "svg", "iframe", "canvas", "template", "nav", "footer", "aside"] {
        s = strip_tag_blocks(&s, tag);
    }

    let mut out = String::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut in_pre = false;

    while i < len {
        if bytes[i] == b'<' {
            if let Some(gt_rel) = s[i..].find('>') {
                let tag_raw = &s[i + 1..i + gt_rel];
                let tag_trim = tag_raw.trim();
                let is_close = tag_trim.starts_with('/');
                let name_part = tag_trim.trim_start_matches('/');
                let tag_name = name_part
                    .split(|c: char| c.is_whitespace() || c == '/')
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();

                match (tag_name.as_str(), is_close) {
                    ("h1", false) => out.push_str("\n\n# "),
                    ("h2", false) => out.push_str("\n\n## "),
                    ("h3", false) => out.push_str("\n\n### "),
                    ("h4", false) => out.push_str("\n\n#### "),
                    ("h1" | "h2" | "h3" | "h4" | "h5" | "h6", true) => out.push_str("\n\n"),
                    ("pre", false) => {
                        in_pre = true;
                        out.push_str("\n```\n");
                    }
                    ("pre", true) => {
                        in_pre = false;
                        out.push_str("\n```\n");
                    }
                    ("code", false) if !in_pre => out.push('`'),
                    ("code", true) if !in_pre => out.push('`'),
                    ("li", false) => out.push_str("\n- "),
                    ("br", _) => out.push('\n'),
                    ("p" | "div" | "section" | "article" | "tr" | "blockquote", false) => out.push('\n'),
                    ("p" | "blockquote" | "ul" | "ol" | "table", true) => out.push('\n'),
                    ("td" | "th", false) => out.push_str(" | "),
                    _ => {}
                }
                i += gt_rel + 1;
                continue;
            }
        }
        let next_lt = s[i..].find('<').map(|r| i + r).unwrap_or(len);
        let text_seg = decode_html_entities(&s[i..next_lt]);
        if in_pre {
            out.push_str(&text_seg);
        } else {
            let mut prev_ws = false;
            for ch in text_seg.chars() {
                if ch.is_whitespace() {
                    if !prev_ws {
                        out.push(' ');
                        prev_ws = true;
                    }
                } else {
                    out.push(ch);
                    prev_ws = false;
                }
            }
        }
        i = next_lt;
    }

    let mut final_lines = Vec::new();
    let mut blank_run = 0usize;
    let mut in_fence = false;
    for line in out.lines() {
        let tr = line.trim();
        if tr.starts_with("```") {
            in_fence = !in_fence;
            blank_run = 0;
            final_lines.push(tr.to_string());
            continue;
        }
        if in_fence {
            final_lines.push(line.to_string());
            continue;
        }
        if tr.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !final_lines.is_empty() {
                final_lines.push(String::new());
            }
        } else {
            blank_run = 0;
            final_lines.push(tr.to_string());
        }
    }
    final_lines.join("\n").trim().to_string()
}

fn clean_inline_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    let decoded = decode_html_entities(&out);
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_html_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi_rel) = s[i..].find(';') {
                if semi_rel <= 12 {
                    let ent = &s[i + 1..i + semi_rel];
                    let rep = match ent {
                        "amp" => Some("&".to_string()),
                        "lt" => Some("<".to_string()),
                        "gt" => Some(">".to_string()),
                        "quot" => Some("\"".to_string()),
                        "apos" | "#39" | "#x27" => Some("'".to_string()),
                        "nbsp" => Some(" ".to_string()),
                        "mdash" => Some("—".to_string()),
                        "ndash" => Some("–".to_string()),
                        "laquo" => Some("«".to_string()),
                        "raquo" => Some("»".to_string()),
                        "hellip" => Some("…".to_string()),
                        _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                            u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32).map(|c| c.to_string())
                        }
                        _ if ent.starts_with('#') => {
                            ent[1..].parse::<u32>().ok().and_then(char::from_u32).map(|c| c.to_string())
                        }
                        _ => None,
                    };
                    if let Some(r) = rep {
                        out.push_str(&r);
                        i += semi_rel + 1;
                        continue;
                    }
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}
