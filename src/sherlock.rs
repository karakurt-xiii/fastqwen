use crate::rag::ChatMsg;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SherlockPhase {
    Analysis,
    Planning,
}

pub fn detect_sherlock_phase(messages: &[ChatMsg], user_input: &str) -> SherlockPhase {
    let lower = user_input.to_lowercase();

    let planning_cues = [
        "спланируй",
        "план",
        "как реализовать",
        "как воплотить",
        "не согласен",
        "без ",
        "plan",
        "strategy",
        "давай план",
    ];

    for cue in &planning_cues {
        if lower.contains(cue) {
            return SherlockPhase::Planning;
        }
    }

    // Check if the previous assistant message offered planning
    let last_assistant = messages.iter().rev().find(|m| m.role == "assistant");
    if let Some(msg) = last_assistant {
        let content_lower = msg.content.to_lowercase();
        if (content_lower.contains("спланировать") || content_lower.contains("не согласен"))
            && !user_input.is_empty()
        {
            return SherlockPhase::Planning;
        }
    }

    SherlockPhase::Analysis
}

pub fn extract_clarifying_questions(stage1_output: &str) -> Option<String> {
    let mut found = false;
    let mut result = String::new();

    for (i, line) in stage1_output.lines().enumerate() {
        let trimmed = line.trim();
        if !found {
            if let Some(pos) = trimmed.to_lowercase().find("needs_info:") {
                found = true;
                let remainder = trimmed[pos + "needs_info:".len()..].trim();
                if !remainder.is_empty() {
                    result.push_str(remainder);
                }
            }
        } else {
            if !trimmed.is_empty() {
                result.push('\n');
                result.push_str(trimmed);
            }
        }
        let _ = i;
    }

    if found && !result.trim().is_empty() {
        Some(result)
    } else {
        None
    }
}

pub fn prompt_analysis_facts(history_ctx: &str, user_input: &str) -> (String, String) {
    let system_prompt = format!(
        "You are a rigorous fact-extraction analyst.\n\
         Context from conversation history:\n{history_ctx}\n\n\
         Instructions:\n\
         1. List all raw facts from the user's input and context as f1, f2, …, fn.\n\
         2. Decompose what is missing to answer the question well.\n\
         3. If critical facts are missing, output:\n\
         NEEDS_INFO:\n\
         followed by 2–3 short, concrete, non-abstract questions in the user's language.\n\
         4. If enough information exists, output ENOUGH_INFO after listing the facts.\n\n\
         Be precise. Do not speculate. Only state what is explicitly given or strongly implied."
    );

    let user_prompt = format!("User input: {user_input}");

    (system_prompt, user_prompt)
}

pub fn prompt_analysis_hypotheses(facts_out: &str, user_input: &str) -> (String, String) {
    let system_prompt = format!(
        "You are a hypothesis generator.\n\
         Given the extracted facts below, generate 6–7 competing hypotheses that could explain \
         or address the user's question. Order them from trivial/obvious to non-trivial/creative.\n\n\
         Facts:\n{facts_out}\n\n\
         Each hypothesis should be a single sentence starting with H1, H2, …, H7.\n\
         Think laterally but stay grounded in the facts."
    );

    let user_prompt = format!("User input: {user_input}");

    (system_prompt, user_prompt)
}

pub fn prompt_analysis_falsify(facts_out: &str, hypotheses_out: &str) -> (String, String) {
    let system_prompt = format!(
        "You are a ruthless critic.\n\
         Your job: break each hypothesis against the facts f1…fn and any contradictions.\n\n\
         Facts:\n{facts_out}\n\n\
         Hypotheses:\n{hypotheses_out}\n\n\
         For each hypothesis:\n\
         1. Attempt to falsify it using the facts.\n\
         2. If it survives partially, rebuild or replace the weak part.\n\
         3. Attack the rebuilt version again.\n\
         4. List surviving hypotheses at the end under 'SURVIVING HYPOTHESES:' with a brief \
         justification for each survivor."
    );

    let user_prompt = String::from("Proceed with falsification.");

    (system_prompt, user_prompt)
}

pub fn prompt_analysis_final(facts_out: &str, falsify_out: &str, user_input: &str) -> (String, String) {
    let system_prompt = format!(
        "You are a clear communicator.\n\
         Based on the surviving hypotheses, present the best options clearly:\n\
         - WHAT (the recommendation)\n\
         - WHY (the reasoning grounded in facts)\n\n\
         Write in the user's language.\n\n\
         Facts:\n{facts_out}\n\n\
         Falsification results:\n{falsify_out}\n\n\
         End with a concise offer: 'Tell me which option you pick and what you are NOT willing \
         to do (hard constraints), and I will build a concrete implementation plan.'"
    );

    let user_prompt = format!("User input: {user_input}");

    (system_prompt, user_prompt)
}

pub fn prompt_plan_macro(history_ctx: &str, user_input: &str) -> (String, String) {
    let system_prompt = format!(
        "You are a grounded, concrete strategist. No moralizing.\n\
         Find any viable path that respects ONLY the user's stated constraints.\n\n\
         Context:\n{history_ctx}\n\n\
         Instructions:\n\
         0. First check if critical planning context is missing (e.g. what real leverage/resources/skills the user has, or what they are strictly NOT willing to do). If critical info is missing and not already in Context, output ONLY:\n\
         NEEDS_INFO:\n\
         followed by 2–3 short, concrete questions in the user's language (always including what they are NOT willing to do) and stop.\n\
         1. Otherwise, fix the end goal explicitly.\n\
         2. List hard negative constraints (what the user is NOT willing to do).\n\
         3. Reverse-engineer the macro strategy BACKWARD from goal to start:\n\
         - What conditions must hold right before the goal?\n\
         - What conditions must hold before those?\n\
         - Continue until you reach the starting state.\n\n\
         Number each macro step M1, M2, … in reverse order (M1 = closest to goal)."
    );

    let user_prompt = format!("User input: {user_input}");

    (system_prompt, user_prompt)
}

pub fn prompt_plan_tactics(macro_out: &str, user_input: &str) -> (String, String) {
    let system_prompt = format!(
        "You are a tactical planner.\n\
         Convert each macro step FORWARD (chronologically) into concrete, grounded actions.\n\n\
         Macro strategy:\n{macro_out}\n\n\
         For each macro step:\n\
         1. Break it into 2–4 concrete actions (numbered T1.1, T1.2, …).\n\
         2. Identify game-tree counter-moves: who can react and how.\n\
         3. For each possible reaction, note the best counter-move.\n\n\
         Be specific. Use real-world logic, not abstractions."
    );

    let user_prompt = format!("User input: {user_input}");

    (system_prompt, user_prompt)
}

pub fn prompt_plan_redteam(macro_out: &str, tactics_out: &str) -> (String, String) {
    let system_prompt = format!(
        "You are a ruthless red-teamer.\n\
         Break every step. Rewrite weak steps. Build a contingency tree.\n\n\
         Macro strategy:\n{macro_out}\n\n\
         Tactics:\n{tactics_out}\n\n\
         For each tactic step:\n\
         1. Identify the most realistic failure mode.\n\
         2. If it fails, what is the fallback?\n\
         3. Build a 'what if' contingency tree covering 2–3 realistic failure branches.\n\n\
         Output the rewritten strong steps and the contingency tree clearly."
    );

    let user_prompt = String::from("Proceed with red-teaming.");

    (system_prompt, user_prompt)
}

pub fn prompt_plan_final(macro_out: &str, redteam_out: &str, user_input: &str) -> (String, String) {
    let system_prompt = format!(
        "You are a clear, structured presenter.\n\
         Present the final concrete, structured implementation plan and contingency tree \
         in the user's language.\n\n\
         Macro strategy:\n{macro_out}\n\n\
         Red-team results:\n{redteam_out}\n\n\
         Format:\n\
         - Goal\n\
         - Hard constraints\n\
         - Step-by-step plan (chronological, concrete actions)\n\
         - Contingency tree (if X fails → do Y)\n\n\
         Be concise. No filler. No moralizing."
    );

    let user_prompt = format!("User input: {user_input}");

    (system_prompt, user_prompt)
}

pub fn prompt_compress_trace(full_trace: &str) -> (String, String) {
    let system_prompt = String::from(
        "You are a trace compressor.\n\
         Compress the multi-stage Sherlock trace into a tight, lossless structured recap.\n\n\
         Output format (≤ 1200 characters total):\n\
         - **Facts:** key facts extracted\n\
         - **Eliminated:** hypotheses/steps eliminated and why (one line each)\n\
         - **Surviving decisions:** key surviving decisions with brief rationale\n\n\
         Be lossless: no critical information should be lost. Be terse: no filler words."
    );

    let user_prompt = format!("Full trace:\n{full_trace}");

    (system_prompt, user_prompt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::ChatMsg;

    #[test]
    fn test_detect_sherlock_phase_planning_cues() {
        let messages = vec![];

        assert_eq!(
            detect_sherlock_phase(&messages, "Спланируй всё"),
            SherlockPhase::Planning
        );
        assert_eq!(
            detect_sherlock_phase(&messages, "давай план действий"),
            SherlockPhase::Planning
        );
        assert_eq!(
            detect_sherlock_phase(&messages, "plan the rollout"),
            SherlockPhase::Planning
        );
        assert_eq!(
            detect_sherlock_phase(&messages, "как реализовать это"),
            SherlockPhase::Planning
        );
        assert_eq!(
            detect_sherlock_phase(&messages, "не согласен с подходом"),
            SherlockPhase::Planning
        );
        assert_eq!(
            detect_sherlock_phase(&messages, "без баз данных"),
            SherlockPhase::Planning
        );
        assert_eq!(
            detect_sherlock_phase(&messages, "strategy for launch"),
            SherlockPhase::Planning
        );
        assert_eq!(
            detect_sherlock_phase(&messages, "как воплотить идею"),
            SherlockPhase::Planning
        );
    }

    #[test]
    fn test_detect_sherlock_phase_analysis() {
        let messages = vec![];
        assert_eq!(
            detect_sherlock_phase(&messages, "что такое ACH?"),
            SherlockPhase::Analysis
        );
        assert_eq!(
            detect_sherlock_phase(&messages, "расскажи подробнее"),
            SherlockPhase::Analysis
        );
    }

    #[test]
    fn test_detect_sherlock_phase_previous_assistant_offered_planning() {
        let messages = vec![
            ChatMsg {
                id: "m1".to_string(),
                role: "assistant".to_string(),
                content: "Хочешь, чтобы я спланировать реализацию?".to_string(),
                reasoning: String::new(),
                archived: false,
                tok_s: 0.0,
                gen_tokens: 0,
                think_ms: 0,
                rag_cards: Vec::new(),
                original_en: String::new(),
                timestamp: 0,
            },
        ];
        assert_eq!(
            detect_sherlock_phase(&messages, "давай"),
            SherlockPhase::Planning
        );
    }

    #[test]
    fn test_detect_sherlock_phase_previous_assistant_offered_planning_empty_input() {
        let messages = vec![
            ChatMsg {
                id: "m1".to_string(),
                role: "assistant".to_string(),
                content: "Хочешь, чтобы я спланировать реализацию?".to_string(),
                reasoning: String::new(),
                archived: false,
                tok_s: 0.0,
                gen_tokens: 0,
                think_ms: 0,
                rag_cards: Vec::new(),
                original_en: String::new(),
                timestamp: 0,
            },
        ];
        // Empty user_input should not trigger planning via previous assistant
        assert_eq!(
            detect_sherlock_phase(&messages, ""),
            SherlockPhase::Analysis
        );
    }

    #[test]
    fn test_extract_clarifying_questions_found() {
        let output = "Some facts here.\nNEEDS_INFO:\nWhat is your budget?\nWhat is the deadline?";
        let result = extract_clarifying_questions(output);
        assert!(result.is_some());
        let q = result.unwrap();
        assert!(q.contains("What is your budget?"));
        assert!(q.contains("What is the deadline?"));
    }

    #[test]
    fn test_extract_clarifying_questions_not_found() {
        let output = "Some facts here.\nENOUGH_INFO";
        let result = extract_clarifying_questions(output);
        assert!(result.is_none());
    }

    #[test]
    fn test_extract_clarifying_questions_empty_after_marker() {
        let output = "Some facts.\nNEEDS_INFO:";
        let result = extract_clarifying_questions(output);
        assert!(result.is_none());
    }

    #[test]
    fn test_extract_clarifying_questions_case_insensitive() {
        let output = "Facts.\nneeds_info:\nQuestion one?\nQuestion two?";
        let result = extract_clarifying_questions(output);
        assert!(result.is_some());
        let q = result.unwrap();
        assert!(q.contains("Question one?"));
        assert!(q.contains("Question two?"));
    }
}
