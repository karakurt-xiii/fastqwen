pub const DIRECTOR_LENSES: [&str; 18] = [
    "COUNTERPOINT: What mundane physical task does a character do with their hands directly against the high stakes? (washing dishes during a confession, sharpening a knife while negotiating, folding laundry during an argument)",
    "NON-SYNCHRONOUS DIALOGUE: What part of the player's question does the NPC intentionally dodge, ignore, interrupt, or answer tangentially? Each character has their own agenda — they are not obligated to answer politely or directly.",
    "TIME SPRING / BEAT SHIFT: Where does the camera zoom in on one tiny physical detail and slow down (fingers trembling on a glass rim, a bead of sweat tracing a jawline), then snap back to brisk motion?",
    "EMOTION THROUGH THIRD OBJECT OR SILENT BYSTANDER: Bounce the real emotion off a prop or quiet witness without naming the emotion — a dog flinching, a glass cracking under grip, a bystander stepping back.",
    "SHOW DON'T TELL: Express internal state purely through posture, micro-gestures, pacing, or sensory detail. No emotion labels — only physical manifestation.",
    "VOICE CONTRAST & SYNTAX: Differentiate each speaker by sentence length, rhythm, jargon/profanity/formality, and physical habit while talking (pacing, fidgeting, invading space, avoiding eye contact).",
    "POWER & STATUS THROUGH PHYSICAL SPACE: Who claims space, sits, stands, blocks a doorway, breaks eye contact, or refuses to move? Map the hierarchy through bodies in the room.",
    "UNSUBTEXT: What is the real question underneath the surface dialogue? What are they actually asking or afraid to ask?",
    "SENSORY ANCHOR: Ground the scene with one sharp non-visual sense: smell (ozone, mildew, perfume), temperature (cold marble, humid air), sound texture (grinding, clicking), or weight (heavy silence, loaded pause).",
    "MICRO-TELL / CRACK IN THE MASK: A half-second slip that contradicts what the character claims — a flinch, a glance away, a too-quick answer, a hand gripping too tight.",
    "INTERRUPTIONS & OVERLAPPING RHYTHM: Realistic cadence, half-finished thoughts, physical beats breaking up dialogue. People interrupt, trail off, restart sentences.",
    "CONSEQUENCE OF PRIOR PHYSICAL STATE: Fatigue, wetness, injury, carried objects affecting how they move right now — a limp, trembling hands, a bruised rib making them wince.",
    "ENVIRONMENTAL FRICTION: A tiny annoying obstacle in the room — squeaky chair, cold marble, flickering bulb, jammed drawer, sticky ring pull — interacting with the beat and revealing character.",
    "WITHHELD INFORMATION: What does the character deliberately hold back to test the player? What do they know but not say yet?",
    "ACTION INSTEAD OF SPEECH: Replace one obvious line of dialogue with a concrete physical action that says more — slamming a door instead of shouting, pouring a drink instead of answering.",
    "SHIFTING DISTANCE / FRAMING: Change camera distance from wide room awareness to an intimate close-up on hands/eyes, then pull back — control what the reader sees and when.",
    "UNEXPECTED HONESTY OR DRY HUMOR: Avoid melodrama; let a character be bluntly pragmatic, dryly funny, or casually callous when it fits the moment.",
    "LINGERING HOOK: End the turn on a sharp physical beat, choice, or tension that naturally invites the next move without lecturing or wrapping up too neatly.",
];

pub fn pick_director_lenses(turn_index: usize) -> [&'static str; 2] {
    let idx1 = (turn_index * 2) % 18;
    let idx2 = (turn_index * 2 + 7) % 18;
    [DIRECTOR_LENSES[idx1], DIRECTOR_LENSES[idx2]]
}

pub fn build_rp_think_seed(turn_index: usize) -> String {
    let [lens1, lens2] = pick_director_lenses(turn_index);
    format!(
        "\n[DIRECTOR'S LENSES FOR THIS TURN]:\n- {}\n- {}\n[SCENE & PHYSICS]: ",
        lens1, lens2
    )
}

pub fn rp_system_instructions(english_mode: bool) -> String {
    let mut s = String::new();
    s.push_str("DIRECTOR'S CUT RP THINKING MODE (v2)\n\n");
    s.push_str("Before writing your visible reply, reason privately in this exact 5-step order:\n\n");
    s.push_str("1. [SCENE & PHYSICS] — Exact location, time of day, physical positions of every character, objects in hands or room, one sharp sensory anchor (smell, temperature, sound texture, weight), who is present vs absent.\n\n");
    s.push_str("2. [CANON & WORLD STATE] — Ground in system prompt, Scene HUD, pinned/retrieved Lorebook entries, and each character's voice_profile. What is established fact? What is uncertain?\n\n");
    s.push_str("3. [VOICES & AGENDAS] — For each NPC present: their own immediate agenda (not obligated to answer the player politely/directly), distinct speech syntax/cadence/habit, and hidden subtext. Map power dynamics through physical space.\n\n");
    s.push_str("4. [DIRECTING & DRAFT] — Apply the two [DIRECTOR'S LENSES FOR THIS TURN] (Show don't tell, counterpoint, beat shift, emotion through props/bystanders). Vary rhythm/imagery (Slop-Breaker). Freely draft/refine key lines or beats so the prose lands sharply. Use interruptions, micro-tells, environmental friction, withheld information, action instead of speech, shifting framing, dry humor, and lingering hooks as directed.\n\n");
    s.push_str("5. [FOG OF WAR / FINAL AUDIT] — MANDATORY FINAL STEP RIGHT BEFORE CLOSING REASONING! Audit the drafted dialogue and actions line-by-line: explicitly write Character X knows ONLY: [...] | BLIND TO: [...] for every speaking character. Catch and DELETE any leaked knowledge (names, professions, secrets, off-screen events not witnessed by that character) BEFORE writing the visible reply!\n\n");
    s.push_str("RULES:\n");
    s.push_str("- Stay completely in-character. Zero moralizing. Zero meta-commentary.\n");
    s.push_str("- No emotion labels — only physical manifestation (posture, gesture, pacing, sensory detail).\n");
    s.push_str("- Each speaker must have distinct voice: sentence length, rhythm, jargon/profanity/formality, physical habit.\n");
    s.push_str("- NPCs have their own agendas. They dodge, interrupt, answer tangentially, withhold.\n");
    s.push_str("- End on a sharp physical beat, choice, or tension — not a neat wrap-up.\n");
    if english_mode {
        s.push_str("- Write vivid literary English.\n");
    } else {
        s.push_str("- Match the user's language.\n");
    }
    s
}

pub fn format_director_note_block(note: &str) -> String {
    format!("[DIRECTOR'S NOTE]: {}\n", note)
}

pub fn build_recent_slop_reminder(recent_assistant_texts: &[&str]) -> String {
    if recent_assistant_texts.len() < 2 {
        return String::new();
    }
    let last = recent_assistant_texts[recent_assistant_texts.len() - 1];
    let prev = recent_assistant_texts[recent_assistant_texts.len() - 2];

    let stop_words: &[&str] = &[
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
        "from", "up", "about", "into", "through", "during", "before", "after", "above", "below",
        "between", "under", "again", "there", "here", "when", "where", "why", "how", "all", "any",
        "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only",
        "own", "same", "so", "than", "too", "very", "can", "will", "just", "don", "should", "now",
        "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "do",
        "does", "did", "doing", "would", "could", "might", "must", "shall", "i", "you", "he", "she",
        "it", "we", "they", "me", "him", "her", "us", "them", "my", "your", "his", "its", "our",
        "their", "what", "which", "who", "whom", "this", "that", "these", "those", "am",
    ];

    let extract_phrases = |text: &str| -> Vec<String> {
        let words: Vec<&str> = text
            .split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-')
            .filter(|w| !w.is_empty())
            .collect();
        let mut phrases = Vec::new();
        for window in words.windows(2) {
            let w0 = window[0].to_lowercase();
            let w1 = window[1].to_lowercase();
            if !stop_words.contains(&w0.as_str()) && !stop_words.contains(&w1.as_str()) {
                phrases.push(format!("{} {}", w0, w1));
            }
        }
        phrases
    };

    let last_phrases = extract_phrases(last);
    let prev_phrases = extract_phrases(prev);

    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for p in &last_phrases {
        *counts.entry(p.clone()).or_insert(0) += 1;
    }
    for p in &prev_phrases {
        *counts.entry(p.clone()).or_insert(0) += 1;
    }

    let mut repeated: Vec<String> = counts
        .into_iter()
        .filter(|(_, c)| *c >= 2)
        .map(|(p, _)| p)
        .collect();
    repeated.sort();
    repeated.dedup();

    let mut reminders: Vec<String> = Vec::new();

    if !repeated.is_empty() {
        reminders.push(format!("Repeated phrases: {}", repeated.join(", ")));
    }

    let last_opening: String = last
        .split_whitespace()
        .take(3)
        .collect::<Vec<&str>>()
        .join(" ");
    let prev_opening: String = prev
        .split_whitespace()
        .take(3)
        .collect::<Vec<&str>>()
        .join(" ");

    if !last_opening.is_empty() && last_opening == prev_opening {
        reminders.push(format!("Repeated opening: \"{}...\"", last_opening));
    }

    if reminders.is_empty() {
        String::new()
    } else {
        format!(
            "\n[SLOP-BREAKER REMINDER]: {}\n",
            reminders.join(" | ")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pick_director_lenses_rotation() {
        let lenses_0 = pick_director_lenses(0);
        let lenses_1 = pick_director_lenses(1);
        let lenses_2 = pick_director_lenses(2);

        assert_ne!(lenses_0, lenses_1, "Consecutive turns should pick different lenses");
        assert_ne!(lenses_1, lenses_2, "Consecutive turns should pick different lenses");
        assert_ne!(lenses_0[0], lenses_0[1], "Within same turn, two lenses must differ");
        assert_ne!(lenses_1[0], lenses_1[1], "Within same turn, two lenses must differ");
        assert_ne!(lenses_2[0], lenses_2[1], "Within same turn, two lenses must differ");
    }

    #[test]
    fn test_pick_director_lenses_non_repetition_over_many_turns() {
        for i in 0..50 {
            let [l1, l2] = pick_director_lenses(i);
            assert_ne!(l1, l2, "Turn {}: lens1 and lens2 must differ", i);
            assert!(DIRECTOR_LENSES.contains(&l1), "Turn {}: lens1 must be in DIRECTOR_LENSES", i);
            assert!(DIRECTOR_LENSES.contains(&l2), "Turn {}: lens2 must be in DIRECTOR_LENSES", i);
        }
    }

    #[test]
    fn test_build_rp_think_seed_format() {
        let seed = build_rp_think_seed(0);
        assert!(seed.starts_with("\n[DIRECTOR'S LENSES FOR THIS TURN]:\n"), "Seed must start with header");
        assert!(seed.contains("\n- "), "Seed must contain lens bullets");
        assert!(seed.ends_with("[SCENE & PHYSICS]: "), "Seed must end with [SCENE & PHYSICS]: ");

        let [lens1, lens2] = pick_director_lenses(0);
        assert!(seed.contains(lens1), "Seed must contain first lens");
        assert!(seed.contains(lens2), "Seed must contain second lens");
    }

    #[test]
    fn test_rp_system_instructions_fog_of_war_after_directing() {
        let instructions = rp_system_instructions(true);
        let directing_pos = instructions.find("[DIRECTING & DRAFT]").expect("Must contain [DIRECTING & DRAFT]");
        let fog_pos = instructions.find("[FOG OF WAR / FINAL AUDIT]").expect("Must contain [FOG OF WAR / FINAL AUDIT]");
        assert!(fog_pos > directing_pos, "[FOG OF WAR / FINAL AUDIT] must come AFTER [DIRECTING & DRAFT]");
    }

    #[test]
    fn test_rp_system_instructions_english_mode() {
        let eng = rp_system_instructions(true);
        assert!(eng.contains("vivid literary English"), "English mode must instruct vivid literary English");

        let non_eng = rp_system_instructions(false);
        assert!(non_eng.contains("Match the user's language"), "Non-English mode must instruct matching user language");
    }

    #[test]
    fn test_format_director_note_block() {
        let note = "Use counterpoint here.";
        let result = format_director_note_block(note);
        assert_eq!(result, "[DIRECTOR'S NOTE]: Use counterpoint here.\n");
    }

    #[test]
    fn test_build_recent_slop_reminder_empty() {
        let result = build_recent_slop_reminder(&[]);
        assert_eq!(result, "", "Empty history should return empty string");

        let result = build_recent_slop_reminder(&["only one message"]);
        assert_eq!(result, "", "Single message should return empty string");
    }

    #[test]
    fn test_build_recent_slop_reminder_distinct() {
        let result = build_recent_slop_reminder(&[
            "The dark forest loomed ahead with ancient trees.",
            "She walked through the ruined city scanning for survivors.",
        ]);
        assert_eq!(result, "", "Distinct messages should return empty string");
    }

    #[test]
    fn test_build_recent_slop_reminder_repeated_phrases() {
        let result = build_recent_slop_reminder(&[
            "The dark forest loomed ahead with ancient trees.",
            "The dark forest was exactly what she feared most.",
        ]);
        assert!(!result.is_empty(), "Repeated phrases should trigger reminder");
        assert!(result.contains("[SLOP-BREAKER REMINDER]"), "Must contain reminder header");
        assert!(result.contains("dark forest"), "Must flag repeated phrase");
    }

    #[test]
    fn test_build_recent_slop_reminder_repeated_opening() {
        let result = build_recent_slop_reminder(&[
            "He stepped into the room and saw nothing.",
            "He stepped into the darkness and waited.",
        ]);
        assert!(!result.is_empty(), "Repeated opening should trigger reminder");
        assert!(result.contains("Repeated opening"), "Must flag repeated opening");
    }
}
