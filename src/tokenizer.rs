use crate::gguf::{GgufFile, GgufVal};
use anyhow::{bail, Result};
use std::collections::HashMap;

/// Qwen 4 GPT-2 Byte-Level BPE Tokenizer (`tokenizer.ggml.pre = qwen4`, `ignore_merges = true`).
pub struct QwenTokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, i32>,
    pub merges: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, i32)>,
    pub eos_id: i32,
    pub pad_id: i32,
    pub im_start_id: i32,
    pub im_end_id: i32,
    pub think_start_id: i32,
    pub think_end_id: i32,
    pub tool_call_start_id: i32,
    pub tool_call_end_id: i32,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_mark(c: char) -> bool {
    // Unicode combining marks (diacritics etc.)
    let u = c as u32;
    (0x0300..=0x036F).contains(&u)
        || (0x1AB0..=0x1AFF).contains(&u)
        || (0x1DC0..=0x1DFF).contains(&u)
        || (0x20D0..=0x20FF).contains(&u)
        || (0xFE20..=0xFE2F).contains(&u)
}

#[inline]
fn is_number(c: char) -> bool {
    c.is_numeric()
}

/// Exact Qwen3.5 / Qwen4 regex pre-tokenizer implemented as a fast O(N) scanner (zero regex crate dependency):
/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize_qwen4<'a>(text: &'a str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let len = text.len();
    let mut i = 0usize;

    while i < len {
        let rest = &text[i..];

        // 1. Contractions: (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
        if bytes[i] == b'\'' {
            if rest.len() >= 2 {
                let b1 = bytes[i + 1].to_ascii_lowercase();
                if matches!(b1, b's' | b't' | b'm' | b'd') {
                    out.push(&text[i..i + 2]);
                    i += 2;
                    continue;
                }
                if rest.len() >= 3 {
                    let b2 = bytes[i + 2].to_ascii_lowercase();
                    if (b1 == b'r' && b2 == b'e')
                        || (b1 == b'v' && b2 == b'e')
                        || (b1 == b'l' && b2 == b'l')
                    {
                        out.push(&text[i..i + 3]);
                        i += 3;
                        continue;
                    }
                }
            }
        }

        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().unwrap();

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_letter(c0) || is_mark(c0) {
            let mut end = c0.len_utf8();
            for (idx, ch) in chars {
                if is_letter(ch) || is_mark(ch) {
                    end = idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }
        if c0 != '\r' && c0 != '\n' && !is_number(c0) {
            if let Some((idx1, c1)) = chars.clone().next() {
                if is_letter(c1) || is_mark(c1) {
                    let mut end = idx1 + c1.len_utf8();
                    let mut it = chars;
                    it.next();
                    for (idx, ch) in it {
                        if is_letter(ch) || is_mark(ch) {
                            end = idx + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
            }
        }

        // 3. \p{N} (single digit per token in Qwen3.5/Qwen4!)
        if is_number(c0) {
            let end = c0.len_utf8();
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let mut p_start = 0usize;
        let mut has_punct = false;
        if c0 == ' ' {
            if let Some((idx1, c1)) = chars.clone().next() {
                if !c1.is_whitespace() && !is_letter(c1) && !is_mark(c1) && !is_number(c1) {
                    p_start = idx1;
                    has_punct = true;
                }
            }
        } else if !c0.is_whitespace() && !is_letter(c0) && !is_mark(c0) && !is_number(c0) {
            p_start = 0;
            has_punct = true;
        }
        if has_punct {
            let mut end = p_start;
            for (idx, ch) in rest[p_start..].char_indices() {
                if !ch.is_whitespace() && !is_letter(ch) && !is_mark(ch) && !is_number(ch) {
                    end = p_start + idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            let nl_base = end;
            for (idx, ch) in rest[nl_base..].char_indices() {
                if ch == '\r' || ch == '\n' {
                    end = nl_base + idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 5. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
        if c0.is_whitespace() {
            let mut ws_end = 0usize;
            let mut last_nl_end = 0usize;
            for (idx, ch) in rest.char_indices() {
                if ch.is_whitespace() {
                    ws_end = idx + ch.len_utf8();
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = ws_end;
                    }
                } else {
                    break;
                }
            }
            if last_nl_end > 0 {
                out.push(&text[i..i + last_nl_end]);
                i += last_nl_end;
                continue;
            }
            // \s+(?!\S): if followed by non-whitespace and ws has >1 chars, leave last ws char for next token!
            if ws_end < rest.len() {
                let ws_slice = &rest[..ws_end];
                if let Some((last_idx, _)) = ws_slice.char_indices().last() {
                    if last_idx > 0 {
                        out.push(&text[i..i + last_idx]);
                        i += last_idx;
                        continue;
                    }
                }
            }
            out.push(&text[i..i + ws_end]);
            i += ws_end;
            continue;
        }

        // Fallback single char
        let end = c0.len_utf8();
        out.push(&text[i..i + end]);
        i += end;
    }

    out
}

impl QwenTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let vocab = match gguf.kv.get("tokenizer.ggml.tokens") {
            Some(GgufVal::StrArr(v)) => v.clone(),
            _ => bail!("Missing tokenizer.ggml.tokens"),
        };
        let token_types = match gguf.kv.get("tokenizer.ggml.token_type") {
            Some(GgufVal::I32Arr(v)) => v.clone(),
            _ => vec![1; vocab.len()],
        };
        let merge_strs = match gguf.kv.get("tokenizer.ggml.merges") {
            Some(GgufVal::StrArr(v)) => v.as_slice(),
            _ => &[],
        };

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut special_tokens = Vec::new();

        for (id, tok) in vocab.iter().enumerate() {
            let iid = id as i32;
            token_to_id.insert(tok.clone(), iid);
            let tt = token_types.get(id).copied().unwrap_or(1);
            if (tt == 3 || tt == 4) && !tok.is_empty() && tok.starts_with('<') && tok.ends_with('>') {
                special_tokens.push((tok.clone(), iid));
            }
        }
        // Ensure core Qwen4 control tokens are always matched specially
        for name in [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ] {
            if let Some(&id) = token_to_id.get(name) {
                if !special_tokens.iter().any(|(s, _)| s == name) {
                    special_tokens.push((name.to_string(), id));
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::with_capacity(merge_strs.len());
        for (rank, line) in merge_strs.iter().enumerate() {
            if let Some(sp) = line.find(' ') {
                let left = line[..sp].to_string();
                let right = line[sp + 1..].to_string();
                merges.insert((left, right), rank);
            }
        }

        let eos_id = gguf.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(248046) as i32;
        let pad_id = gguf.get_u32("tokenizer.ggml.padding_token_id").unwrap_or(248044) as i32;
        let im_start_id = *token_to_id.get("<|im_start|>").unwrap_or(&248045);
        let im_end_id = *token_to_id.get("<|im_end|>").unwrap_or(&248046);
        let think_start_id = *token_to_id.get("<think>").unwrap_or(&248068);
        let think_end_id = *token_to_id.get("</think>").unwrap_or(&248069);
        let tool_call_start_id = *token_to_id.get("<tool_call>").unwrap_or(&248058);
        let tool_call_end_id = *token_to_id.get("</tool_call>").unwrap_or(&248059);

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            special_tokens,
            eos_id,
            pad_id,
            im_start_id,
            im_end_id,
            think_start_id,
            think_end_id,
            tool_call_start_id,
            tool_call_end_id,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Official Qwen 4 chat template:
    /// `<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n`
    /// + optional user system prompt + user turn + `<|im_start|>assistant\n<think>` (or `<think></think>` if off)
    pub fn format_chat_prompt(&self, user_msg: &str, effort: &str, system_prompt: Option<&str>) -> String {
        let eff = match effort {
            "off" | "low" | "high" | "xhigh" => effort,
            _ => "high",
        };
        let mut s = format!("<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n", eff);
        if let Some(sp) = system_prompt {
            let trimmed = sp.trim();
            if !trimmed.is_empty() {
                s.push_str("<|im_start|>system\n");
                s.push_str(trimmed);
                s.push_str("<|im_end|>\n");
            }
        }
        s.push_str("<|im_start|>user\n");
        s.push_str(user_msg);
        s.push_str("<|im_end|>\n<|im_start|>assistant\n<think>");
        if eff == "off" {
            s.push_str("</think>");
        }
        s
    }

    pub fn encode(&self, text: &str, _add_bos: bool) -> Vec<i32> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut best: Option<(usize, usize, i32)> = None;
            for (st, sid) in &self.special_tokens {
                if let Some(pos) = rest.find(st.as_str()) {
                    let better = match best {
                        None => true,
                        Some((bp, bl, _)) => pos < bp || (pos == bp && st.len() > bl),
                    };
                    if better {
                        best = Some((pos, st.len(), *sid));
                    }
                }
            }

            if let Some((pos, slen, sid)) = best {
                if pos > 0 {
                    self.encode_chunk(&rest[..pos], &mut ids);
                }
                ids.push(sid);
                rest = &rest[pos + slen..];
            } else {
                self.encode_chunk(rest, &mut ids);
                break;
            }
        }
        ids
    }

    fn encode_chunk(&self, chunk: &str, out: &mut Vec<i32>) {
        for piece in pretokenize_qwen4(chunk) {
            let mut bpe_str = String::with_capacity(piece.len() * 2);
            for &b in piece.as_bytes() {
                bpe_str.push(self.byte_to_char[b as usize]);
            }
            // qwen4 sets ignore_merges = true: direct vocab match skips BPE merges!
            if let Some(&id) = self.token_to_id.get(&bpe_str) {
                out.push(id);
                continue;
            }
            self.encode_bpe_piece(&bpe_str, out);
        }
    }

    fn encode_bpe_piece(&self, piece: &str, out: &mut Vec<i32>) {
        let mut symbols: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
        if symbols.is_empty() {
            return;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            if let Some(idx) = best_idx {
                let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                symbols[idx] = merged;
                symbols.remove(idx + 1);
            } else {
                break;
            }
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                for ch in sym.chars() {
                    let s = ch.to_string();
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    pub fn decode_token_bytes(&self, id: i32) -> Vec<u8> {
        if id < 0 || (id as usize) >= self.vocab.len() {
            return Vec::new();
        }
        let s = &self.vocab[id as usize];
        // Special/control tokens decode as literal UTF-8
        if s.starts_with("<|") && s.ends_with("|>") {
            return s.as_bytes().to_vec();
        }
        if s == "<think>" || s == "</think>" {
            return s.as_bytes().to_vec();
        }
        let mut bytes = Vec::with_capacity(s.len());
        for ch in s.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        bytes
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
