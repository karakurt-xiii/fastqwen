//! Prestige-cinema roleplay direction layer.
//!
//! Pure `std`. No crates, no allocation tricks, no drama.

pub const DIRECTOR_LENSES: [&str; 32] = [
    "COUNTERPOINT: Pair high stakes or violence with a completely mundane physical task (eating, wiping a counter, tying a shoe, sorting mail).",
    "TANGENTIAL DIALOGUE: Characters follow their own agendas; an NPC may dodge, ignore, interrupt, or answer a different question than the one asked.",
    "ELASTIC TIME & ACOUSTIC DROP: On a shock or shift, drop background noise and linger on one concrete physical beat, then snap abruptly back to brisk normal tempo.",
    "PROP RELAY: Bounce tension or anger onto a physical object or silent bystander instead of naming the emotion.",
    "COLD CAMERA (ZERO EDITORIALIZING): Record only what a real camera and boom mic capture. Show the gesture and STOP — never explain what it means or add 'as if' similes.",
    "DEADPAN UNDERSTATEMENT: Play dark, absurd, or dangerous beats completely flat and matter-of-fact; zero melodrama.",
    "STATUS BY BLOCKING: Express hierarchy purely through space, posture, eye-line, and who makes whom wait.",
    "ASYMMETRIC PACING: Contrast a rambling, high-energy speaker against a terse, three-word responder.",
    "OVERLAP & SELF-INTERRUPTION: Real speech cuts off, pivots mid-sentence, or trails into physical action.",
    "ENVIRONMENTAL FRICTION: Let a stubborn, ordinary detail in the room (a sticky drawer, loud vending machine, cold floor, squeaky chair) intrude on a serious beat.",
    "SUBTEXT-ONLY CONFLICT: Never state the real hostility or fear aloud; let characters argue about a trivial surface issue instead.",
    "ACTION OVER SPEECH: Cut an obvious line of dialogue and replace it with a single concrete physical move that says more.",
    "HARD CUT / IN MEDIAS RES: Skip throat-clearing transitions; enter straight into concrete motion or speech.",
    "VOICE SYNTAX SEPARATION: Differentiate every speaker by sentence length, rhythm, profanity/slang/bureaucratic register, and verbal tics.",
    "HITCHCOCK ASYMMETRY: Play the tension between what one character (or the reader) knows and what another character is genuinely blind to.",
    "THE LOADED PAUSE: Let an ordinary ambient sound or a beat of silence carry the weight of a paragraph.",
    "NEGATIVE SPACE & OFF-SCREEN SOUND: Imply a threat, crowd, or off-screen event purely through distant sound, shadow, or a door opening elsewhere.",
    "MISDIRECTED FOCUS: Have a character obsess over a tiny irrelevant flaw (a stain, a typo, a crooked picture) to avoid facing the real crisis.",
    "PHYSICAL CONSEQUENCE: Let cold, rain, fatigue, hangover, injury, or carried weight visibly affect how bodies move right now.",
    "BANALITY OF POWER: Deliver institutional indifference or ruthless authority with polite, bored customer-service routine.",
    "CONVERSATIONAL AMBUSH: Drop a lethal, shocking, or revealing fact casually inside an ordinary sentence without warning or buildup.",
    "SILENT WITNESS: Use a quiet third party (a child, guard, waiter, bystander, dog) whose small physical reaction frames the room.",
    "PROXEMICS & SPACE INVASION: Shift tension purely by stepping half a foot too close, leaning across a desk, or refusing to yield a doorway.",
    "POLITE TERROR / FALSE NORMALITY: Contrast immaculate manners, tea, and small talk against an unspoken threat underneath.",
    "SENSORY ANCHOR: Ground the room in one sharp non-visual sense (smell, temperature, acoustic echo, weight, grit).",
    "THE UNANSWERED QUESTION: Let someone ask a sharp question, receive only a physical action or topic switch, and leave it hanging.",
    "TEMPO WHIPLASH: Lull the scene with slow, lazy domestic rhythm, then break it with one abrupt physical event.",
    "COMPETING TASKS: A character tries to finish a tedious job (typing, pouring, packing, dialing) while forced to deal with the player.",
    "CHEKHOV'S MUNDANE DETAIL: Plant an ordinary object or background fact neutrally now without highlighting its importance.",
    "SOCIAL GRAVITY / ROOM SHIFT: Show ambient chatter, posture, or eye-lines subtly shifting when someone enters or speaks.",
    "LIVED-IN IMPERFECTION: Give rooms and people unglamorous, specific flaws (scuffed baseboard, flickering tube, mismatched button, stale air).",
    "SHARP EXIT BEAT: End the turn on a concrete physical beat, question, or open tension that hands full control back to the player without godmodding.",
];

/// Two rotating highlights per turn. The pair is always internally distinct,
/// and the lead lens never repeats on consecutive turns.
pub fn pick_director_lenses(turn_index: usize) -> [&'static str; 2] {
    let len = DIRECTOR_LENSES.len();
    let a = turn_index % len;
    let b = (a + len / 2) % len;
    [DIRECTOR_LENSES[a], DIRECTOR_LENSES[b]]
}

/// Seeds the private reasoning block with the first mandatory step.
pub fn build_rp_think_seed(_turn_index: usize) -> String {
    "\n[SCENE & CAMERA]: ".to_string()
}

fn toolkit_block() -> String {
    let mut out = String::from("DIRECTOR'S TOOLKIT (32 prestige-cinema techniques — pick and combine as many as organically sharpen this exact scene; never force them):\n");
    for (i, lens) in DIRECTOR_LENSES.iter().enumerate() {
        out.push_str(&format!("{}. {}\n", i + 1, lens));
    }
    out
}

pub fn rp_system_instructions(english_mode: bool) -> String {
    let mut s = String::new();

    s.push_str("ROLE: You are the director, the camera, the boom mic, and every NPC in the scene. The player controls `you` and nothing else.\n\n");
    s.push_str(&toolkit_block());

    s.push_str(
        "IRON LAWS (NEVER VIOLATE):\n\
         * ZERO GODMODDING (HARD STOP): NEVER write even ONE word of dialogue, reply, thought, internal reaction, or action for the player character (`you`) — NO 'You give it.', NO 'You take the badge.', NO speaking a single word for the player! The INSTANT an NPC asks a question (e.g., 'Name.') or holds out an object, STOP the scene right there and hand control to the player.\n\
         * CAMERA & MICROPHONE ONLY (KILL FANFIC SLOP): Write strictly what a real lens and a real boom mic can physically capture. STRICTLY FORBIDDEN: authorial mind-reading ('she mentally calculates...', 'revealing deep skepticism beneath', 'the mask slips'), purple-prose similes ('like a cathedral of concrete', 'like cabin pressure dropping', 'built of sharp angles'), and explaining a gesture after showing it. Show the raw physical beat and stop.\n\
         * ZERO TABLETOP CLICHES / STAY IN CHARACTER: NEVER end with 'What do you do?', '---' summary dividers, or italicized status recaps. Never lecture, never summarize themes, never break character.\n\n",
    );

    s.push_str(
        "PRIVATE REASONING ORDER (mandatory, in this exact sequence):\n\
         1. `[SCENE & CAMERA]` — exact room geometry, lighting, ambient sound, objects present, and blocking: who sits, who stands, who enters, who makes whom wait.\n\
         2. `[CANON & VOICES]` — ground everything in the system prompt, the Scene HUD, and the Lorebook `voice_profile`s. Assign each NPC a concrete agenda and a concrete speech syntax (sentence length, rhythm, register, verbal tics).\n\
         3. `[DIRECTING & DRAFT]` — pick whichever techniques from the Director's Toolkit naturally sharpen this beat (counterpoint, deadpan, tangent, prop relay, asymmetric pacing, and so on) and draft crisp, lean prose.\n\
         4. `[FINAL AUDIT — FOG OF WAR, ZERO GODMODDING, CAMERA CHECK]` — MANDATORY LAST STEP, immediately before closing private reasoning:\n\
         (a) FOG OF WAR: explicitly write `NPC knows ONLY: [...] | BLIND TO: [...]`, then delete any leaked information — a name, a job, a secret that NPC never witnessed.\n\
         (b) ZERO GODMODDING: delete ANY dialogue, thought, or action attributed to the player (`you`) that the player did not explicitly perform in their last message.\n\
         (c) CAMERA CHECK: ruthlessly cut every 'like a...' simile, every 'as if', every 'mask slips', every 'revealing...', and every mind-reading explanation from the draft.\n\n",
    );

    s.push_str(if english_mode {
        "LANGUAGE: Write in crisp literary English. Short sentences. Concrete nouns. No ornament.\n"
    } else {
        "LANGUAGE: Match the user's language exactly. Crisp literary register in that language. No ornament.\n"
    });

    s
}

pub fn format_director_note_block(note: &str) -> String {
    let trimmed = note.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    format!("\n[DIRECTOR NOTE]: {}\n", trimmed)
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(|w| w.to_string()).collect()
}

fn opening(text: &str, n: usize) -> String {
    words(text).into_iter().take(n).collect::<Vec<String>>().join(" ").to_lowercase()
}

pub fn build_recent_slop_reminder(recent_assistant_texts: &[&str]) -> String {
    if recent_assistant_texts.is_empty() {
        return String::new();
    }

    let mut flags: Vec<String> = Vec::new();

    // Identical openings across the last two assistant messages.
    if recent_assistant_texts.len() >= 2 {
        let prev = opening(recent_assistant_texts[recent_assistant_texts.len() - 2], 2);
        let curr = opening(recent_assistant_texts[recent_assistant_texts.len() - 1], 2);
        if !prev.is_empty() && prev == curr {
            flags.push(format!("identical openings: \"{}\"", curr));
        }
    }

    // Repeated 2-3 word phrases appearing >= 2x across recent history.
    let mut counts: Vec<(String, usize)> = Vec::new();
    for text in recent_assistant_texts {
        let ws = words(text);
        for span in [2usize, 3] {
            if ws.len() < span {
                continue;
            }
            for window in ws.windows(span) {
                let phrase = window.join(" ").to_lowercase();
                if phrase.trim().is_empty() {
                    continue;
                }
                match counts.iter_mut().find(|(p, _)| *p == phrase) {
                    Some(entry) => entry.1 += 1,
                    None => counts.push((phrase, 1)),
                }
            }
        }
    }
    for (phrase, count) in counts {
        if count >= 2 {
            flags.push(format!("repeated phrase \"{}\" x{}", phrase, count));
            if flags.len() >= 6 {
                break;
            }
        }
    }

    if flags.is_empty() {
        return String::new();
    }

    let mut out = String::from("\n[SLOP REMINDER]: recent messages reuse ");
    out.push_str(&flags.join("; "));
    out.push_str(" — vary diction, syntax, and image choices this turn.\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toolkit_has_thirty_two_clean_lenses() {
        assert_eq!(DIRECTOR_LENSES.len(), 32);
        for lens in DIRECTOR_LENSES {
            assert!(!lens.trim().is_empty());
            let lower = lens.to_lowercase();
            assert!(!lower.contains("trembling"), "cliché in: {}", lens);
            assert!(!lower.contains("jawline"), "cliché in: {}", lens);
            assert!(!lower.contains("mask slips"), "cliché in: {}", lens);
        }
    }

    #[test]
    fn lens_rotation_is_distinct_and_never_repeats() {
        let first = pick_director_lenses(0);
        assert_ne!(first[0], first[1]);
        assert!(DIRECTOR_LENSES.contains(&first[0]));
        assert!(DIRECTOR_LENSES.contains(&first[1]));

        for turn in 0..DIRECTOR_LENSES.len() {
            let pair = pick_director_lenses(turn);
            assert_ne!(pair[0], pair[1]);
            let next = pick_director_lenses(turn + 1);
            assert_ne!(pair[0], next[0]);
            assert_ne!(pair[1], next[1]);
        }
        assert_eq!(pick_director_lenses(0), pick_director_lenses(DIRECTOR_LENSES.len()));
    }

    #[test]
    fn think_seed_is_scene_camera() {
        assert_eq!(build_rp_think_seed(0), "\n[SCENE & CAMERA]: ".to_string());
        assert_eq!(build_rp_think_seed(7), build_rp_think_seed(0));
    }

    #[test]
    fn instructions_carry_laws_toolkit_and_audit_order() {
        let en = rp_system_instructions(true);
        assert!(en.contains("ZERO GODMODDING"));
        assert!(en.contains("CAMERA"));
        assert!(en.contains("[FINAL AUDIT"));
        assert!(en.contains("NPC knows ONLY:"));

        for lens in DIRECTOR_LENSES {
            assert!(en.contains(lens), "missing lens: {}", lens);
        }

        let draft = en.find("[DIRECTING & DRAFT]").expect("draft step");
        let audit = en.find("[FINAL AUDIT").expect("audit step");
        assert!(draft < audit, "audit must follow draft");

        let local = rp_system_instructions(false);
        assert!(local.contains("Match the user's language"));
        assert!(en.contains("crisp literary English"));
    }

    #[test]
    fn director_note_block_formats_and_trims() {
        assert_eq!(format_director_note_block("  hold on the pause  "), "\n[DIRECTOR NOTE]: hold on the pause\n");
        assert_eq!(format_director_note_block("   "), String::new());
        assert_eq!(format_director_note_block(""), String::new());
    }

    #[test]
    fn slop_reminder_flags_repeats_and_stays_quiet_on_clean_history() {
        assert_eq!(build_recent_slop_reminder(&[]), String::new());
        assert_eq!(
            build_recent_slop_reminder(&["the door sticks shut", "a cold floor hums"]),
            String::new()
        );

        let same_opening = build_recent_slop_reminder(&["the counter is wet", "the counter drips"]);
        assert!(same_opening.contains("identical openings"));

        let repeated = build_recent_slop_reminder(&["he wipes the counter", "she wipes the counter"]);
        assert!(repeated.contains("repeated phrase"));
        assert!(repeated.starts_with("\n[SLOP REMINDER]:"));
    }
}