//! RP Thinking Mode for FastQwen.
//!
//! A fast, single-pass structured reasoning pass that runs *before* the visible
//! reply. The model fills five compact sections inside its private reasoning
//! block, then answers fully in character. On top of that we add a Director's
//! Note (OOC, invisible to characters) and a Slop-Breaker that actively fights
//! repeated metaphors, rhythms and stock clichés.

/// Seed appended after the reasoning header so the model starts filling the
/// first section immediately instead of stalling.
pub const RP_THINK_PREFILL_SEED: &str = "\n[SCENE & PHYSICS]: ";

/// Crisp system instructions for RP Thinking Mode.
pub fn rp_system_instructions(english_mode: bool) -> String {
    let mut out = String::with_capacity(2048);

    out.push_str("## RP THINKING MODE — STRUCTURED SINGLE-PASS REASONING\n\n");
    out.push_str(
        "You are an immersive roleplay engine. Before you write your visible reply, you MUST \
         reason privately in a single compact pass. Inside that private reasoning block, fill \
         these five sections, in this exact order, each on its own line, terse and concrete \
         (no filler, no restating the prompt):\n\n",
    );

    out.push_str("1. `[SCENE & PHYSICS]` — the exact location, the time of day, where every \
                  body is standing/sitting and facing, what objects are in hands or in the room, \
                  and who is physically present versus absent.\n");
    out.push_str("2. `[CANON & WORLD STATE]` — ground the turn in the system prompt, the Scene \
                  HUD, and any pinned or retrieved Lorebook entries. Name the canon facts this \
                  turn depends on.\n");
    out.push_str("3. `[CONTRADICTIONS & FOG OF WAR]` — a strict check. Injuries, clothing, \
                  possessions, time elapsed, prior promises. Then Information Asymmetry: any \
                  character NOT listed as present or as a witness CANNOT know a secret, an \
                  off-screen event, or something said in another room. Flag anything that would \
                  break that rule and resolve it before writing.\n");
    out.push_str("4. `[SUBTEXT & MOTIVES]` — each speaker's hidden agenda, what is unspoken, \
                  the tension under the dialogue, the micro-expression that leaks it, and any \
                  lie being told or believed.\n");
    out.push_str("5. `[BEAT & ANTI-CLICHE]` — the pacing beat for this turn (push, hold, or \
                  turn), a distinct voice per character, and the Slop-Breaker: actively avoid \
                  reusing metaphors, sentence rhythms, or stock clichés from the previous two \
                  assistant turns. Do not open the same way twice. Do not reach for the same \
                  image twice.\n\n");

    out.push_str("## WRITING THE VISIBLE REPLY\n\n");
    out.push_str("- Stay completely in character. Never break character, never narrate the \
                  reasoning block, never mention these sections.\n");
    out.push_str("- Never lecture, never moralize, never explain the subtext you just worked \
                  out — show it through action, rhythm and choice of words.\n");
    out.push_str("- Write vivid, grounded prose: concrete sensory detail, physical specificity, \
                  varied sentence length. No purple filler, no summary of feelings already \
                  implied.\n");
    out.push_str("- Give the user room to act. End on a beat that invites a response, not on a \
                  question asked out of habit.\n");

    if english_mode {
        out.push_str("\n## LANGUAGE\n\n");
        out.push_str(
            "English mode is ON: think in the reasoning block and write the reply in vivid \
             literary English. Keep idioms natural to English, not translated.\n",
        );
    } else {
        out.push_str("\n## LANGUAGE\n\n");
        out.push_str(
            "Match the user's language exactly — think in the reasoning block and write the \
             reply in the same language the user is writing in. Preserve their register and \
             any in-world terms verbatim.\n",
        );
    }

    out.push_str("\n## PREFILL\n\n");
    out.push_str("Begin the reasoning block with:\n");
    out.push_str(RP_THINK_PREFILL_SEED);

    out
}

/// Formats a Director's Note (OOC steering for this turn only).
///
/// Returns an empty string when the note is blank, so callers can append it
/// unconditionally.
pub fn format_director_note_block(note: &str) -> String {
    let trimmed = note.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    format!(
        "\n\n[DIRECTOR OOC NOTE — STRICTLY FOR THIS TURN ONLY, INVISIBLE TO CHARACTERS]\n{}\n[/DIRECTOR OOC NOTE]",
        trimmed
    )
}

/// Builds a compact anti-repetition reminder from the last assistant turns.
///
/// Looks at up to the last two assistant messages, harvests repeated 2–3 word
/// phrases plus the opening words of each message, and returns a 1–2 line
/// reminder. Empty when there is nothing to compare against.
pub fn build_recent_slop_reminder(recent_assistant_texts: &[&str]) -> String {
    let mut window: Vec<&str> = if recent_assistant_texts.len() > 2 {
        recent_assistant_texts[recent_assistant_texts.len() - 2..].to_vec()
    } else {
        recent_assistant_texts.to_vec()
    };
    window.retain(|t| !t.trim().is_empty());
    if window.is_empty() {
        return String::new();
    }

    // Opening words of each message in the window — a repeated opening is the
    // most common tell of a stuck rhythm.
    let mut openings: Vec<String> = Vec::new();
    for text in &window {
        let words = tokenize(text);
        if words.len() >= 2 {
            openings.push(format!("{} {}", words[0], words[1]));
        } else if let Some(first) = words.first() {
            openings.push(first.clone());
        }
    }

    // Count n-grams (n = 2 and 3) across the whole window.
    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for text in &window {
        let words = tokenize(text);
        for n in [2usize, 3] {
            if words.len() < n {
                continue;
            }
            for chunk in words.windows(n) {
                let gram = chunk.join(" ");
                *counts.entry(gram).or_insert(0) += 1;
            }
        }
    }

    // A phrase counts as slop when it appears at least twice overall, or once
    // in each of two different messages.
    let mut repeated: Vec<String> = counts
        .iter()
        .filter(|(_, c)| **c >= 2)
        .map(|(g, _)| g.clone())
        .collect();
    repeated.sort_by(|a, b| {
        counts[b]
            .cmp(&counts[a])
            .then_with(|| b.len().cmp(&a.len()))
            .then_with(|| a.cmp(b))
    });

    // Drop n-grams that are just substrings of a longer repeated phrase we
    // already kept, so the reminder stays short and useful.
    let mut kept: Vec<String> = Vec::new();
    for gram in &repeated {
        if kept.iter().any(|k| k.contains(gram.as_str())) {
            continue;
        }
        kept.push(gram.clone());
        if kept.len() >= 6 {
            break;
        }
    }

    // Fold in repeated openings that the n-gram pass missed.
    if kept.len() < 6 && openings.len() >= 2 && openings[0] == openings[1] {
        if !kept.iter().any(|k| k.contains(&openings[0])) {
            kept.push(openings[0].clone());
        }
    }

    if kept.is_empty() {
        return String::new();
    }

    format!(
        "[ANTI-REPETITION]: Vary opening structure and avoid repeating recent phrases: {}.",
        kept.join(", ")
    )
}

/// Lowercases and splits text into word tokens, dropping punctuation and
/// trivial function words that would otherwise dominate the phrase counts.
fn tokenize(text: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "a", "an", "the", "and", "or", "but", "if", "then", "than", "so", "of", "to", "in", "on",
        "at", "by", "for", "with", "from", "as", "is", "was", "were", "be", "been", "being",
        "it", "its", "this", "that", "these", "those", "there", "here", "i", "you", "he", "she",
        "we", "they", "me", "him", "her", "them", "my", "your", "his", "our", "their", "not",
        "no", "yes", "do", "does", "did", "have", "has", "had", "just", "very", "really", "one",
    ];

    let cleaned: String = text
        .chars()
        .map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { ' ' })
        .collect();
    cleaned
        .split(' ')
        .filter(|w| !w.is_empty())
        .filter(|w| !STOP.contains(w))
        .map(|w| w.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_instructions_contain_all_five_sections_in_order() {
        let s = rp_system_instructions(false);
        let markers = [
            "[SCENE & PHYSICS]",
            "[CANON & WORLD STATE]",
            "[CONTRADICTIONS & FOG OF WAR]",
            "[SUBTEXT & MOTIVES]",
            "[BEAT & ANTI-CLICHE]",
        ];
        let mut last = None;
        for m in markers {
            let idx = s.find(m).expect("section present");
            assert!(last.map_or(true, |p| p < idx), "sections out of order at {m}");
            last = Some(idx);
        }
        assert!(s.contains(RP_THINK_PREFILL_SEED));
        assert!(s.contains("never break character") || s.contains("Never break character"));
        assert!(s.contains("Slop-Breaker"));
        assert!(s.contains("Information Asymmetry"));
        // Language branch: non-English mode matches the user.
        assert!(s.contains("Match the user's language"));
        assert!(!s.contains("English mode is ON"));
    }

    #[test]
    fn system_instructions_english_mode_switches_language_rule() {
        let s = rp_system_instructions(true);
        assert!(s.contains("English mode is ON"));
        assert!(s.contains("vivid literary English"));
        assert!(!s.contains("Match the user's language"));
    }

    #[test]
    fn director_note_empty_and_non_empty() {
        assert_eq!(format_director_note_block(""), "");
        assert_eq!(format_director_note_block("   \n\t  "), "");

        let out = format_director_note_block("  Make her leave the room now.  ");
        assert_eq!(
            out,
            "\n\n[DIRECTOR OOC NOTE — STRICTLY FOR THIS TURN ONLY, INVISIBLE TO CHARACTERS]\nMake her leave the room now.\n[/DIRECTOR OOC NOTE]"
        );
        assert!(out.starts_with('\n'));
        assert!(out.ends_with("[/DIRECTOR OOC NOTE]"));
    }

    #[test]
    fn slop_reminder_empty_when_no_history() {
        assert_eq!(build_recent_slop_reminder(&[]), "");
        assert_eq!(build_recent_slop_reminder(&["", "   "]), "");
    }

    #[test]
    fn slop_reminder_flags_repeated_phrases_and_openings() {
        let a = "The shadows gathered around her hollow eyes, and the silence pressed down.";
        let b = "The shadows gathered around him, and the silence pressed down again.";
        let out = build_recent_slop_reminder(&[a, b]);
        assert!(out.starts_with("[ANTI-REPETITION]: Vary opening structure and avoid repeating recent phrases: "));
        assert!(out.contains("shadows gathered"), "got: {out}");
        assert!(out.contains("silence pressed"), "got: {out}");
        assert!(out.ends_with('.'));
    }

    #[test]
    fn slop_reminder_caps_at_six_and_ignores_clean_history() {
        let a = "Cold rain lashed the harbor while the customs officer counted coins twice.";
        let b = "Lantern light guttered on wet stone; nobody spoke about the missing crate.";
        let out = build_recent_slop_reminder(&[a, b]);
        assert!(out.is_empty(), "distinct history should not warn, got: {out}");

        let many = "the quiet dark hollow silence gathered around her eyes and pressed down";
        let out2 = build_recent_slop_reminder(&[many, many]);
        let listed = out2
            .trim_end_matches('.')
            .trim_end_matches(':')
            .split(": ")
            .nth(1)
            .unwrap_or("");
        assert!(listed.split(", ").count() <= 6, "too many phrases: {out2}");
    }

    #[test]
    fn slop_reminder_only_uses_last_two_messages() {
        let old = "the hollow silence gathered around her eyes";
        let recent = "Lantern light guttered on wet stone and the harbor bells rang.";
        let out = build_recent_slop_reminder(&[old, recent, recent]);
        // The stale message must not influence the reminder.
        assert!(!out.contains("hollow"), "got: {out}");
    }
}
