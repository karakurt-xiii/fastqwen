//! Prompt Lookup Decoding (PLD): n-gram speculative drafting over a token history buffer.

/// Draft up to `max_draft` continuation tokens for `anchor_tok` by looking up
/// recent occurrences of the anchor's n-gram context inside `history`.
///
/// The current sequence is `history ++ [anchor_tok]`.
///
/// Returns the number of draft tokens written into `out[..k]`.
pub fn lookup_draft_tokens(history: &[i32], anchor_tok: i32, max_draft: usize, out: &mut [i32]) -> usize {
    let cap = out.len().min(3);
    if cap == 0 || history.len() < 3 {
        return 0;
    }
    let max_draft = cap.min(max_draft);
    if max_draft == 0 {
        return 0;
    }

    // Try the longest context first, then fall back to the shorter one.
    for n in [4usize, 3] {
        if let Some(k) = find_draft(history, anchor_tok, n, max_draft, out) {
            return k;
        }
    }
    0
}

/// Scan backwards for the most recent occurrence of the n-gram
/// `history[len-n+1..] ++ [anchor_tok]` that has at least one following token.
fn find_draft(history: &[i32], anchor_tok: i32, n: usize, max_draft: usize, out: &mut [i32]) -> Option<usize> {
    if history.len() < n {
        return None;
    }
    // Bound the scan so latency stays O(1) regardless of history length.
    let scan_floor = history.len().saturating_sub(8192);
    let ctx_start = history.len() - (n - 1);

    let mut i = history.len().saturating_sub(n);
    loop {
        if i < scan_floor {
            return None;
        }
        if history[i..i + n - 1] == history[ctx_start..] && history[i + n - 1] == anchor_tok {
            let match_end = i + n;
            if match_end < history.len() {
                let k = max_draft.min(history.len() - match_end);
                out[..k].copy_from_slice(&history[match_end..match_end + k]);
                return Some(k);
            }
            // Match sits at the very end of history: nothing to draft, keep scanning.
        }
        if i == 0 {
            return None;
        }
        i -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::lookup_draft_tokens;

    fn draft(history: &[i32], anchor: i32, max_draft: usize) -> Vec<i32> {
        let mut out = [0i32; 8];
        let k = lookup_draft_tokens(history, anchor, max_draft, &mut out);
        out[..k].to_vec()
    }

    #[test]
    fn four_gram_match_returns_three_tokens() {
        let history = [10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30];
        assert_eq!(draft(&history, 40, 3), vec![50, 60, 70]);
    }

    #[test]
    fn three_gram_fallback_match() {
        let history = [1, 20, 30, 40, 55, 66, 99, 2, 20, 30];
        assert_eq!(draft(&history, 40, 3), vec![55, 66, 99]);
    }

    #[test]
    fn most_recent_match_wins() {
        let history = [10, 20, 30, 40, 1, 2, 3, 10, 20, 30, 40, 7, 8, 9, 10, 20, 30];
        assert_eq!(draft(&history, 40, 3), vec![7, 8, 9]);
    }

    #[test]
    fn no_match_and_edge_cases() {
        assert_eq!(draft(&[1, 2], 3, 3), Vec::<i32>::new());
        assert_eq!(draft(&[1, 2, 3, 4, 5], 6, 0), Vec::<i32>::new());
        assert_eq!(draft(&[1, 2, 3, 4, 5], 99, 3), Vec::<i32>::new());
        // Match only at end of history (no following tokens) -> returns 0
        assert_eq!(draft(&[10, 20, 30, 40], 40, 3), Vec::<i32>::new());
    }
}
