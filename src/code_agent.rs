use crate::code_tools::code_tools_json;
use crate::code_wiki::{CodeChatMsg, CodeProject, CodeProjectStore, CodeWikiStore, PlanStep};
use crate::web_tools::{render_qwen4_tools_block, WebMode};

const IM_START: &str = concat!("<|im_", "start|>");
const IM_END: &str = concat!("<|im_", "end|>");
const THINK_OPEN: &str = concat!("<", "think>");
const THINK_CLOSE: &str = concat!("</", "think>");
const VIS_TAG: &str = concat!("<|vision_", "start|><|image_", "pad|><|vision_", "end|>");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeMode {
    Plan,
    Code,
    Sherlock,
}

impl CodeMode {
    pub fn parse(s: Option<&str>) -> Self {
        match s.map(|s| s.to_lowercase()).as_deref() {
            Some("plan") => CodeMode::Plan,
            Some("sherlock") => CodeMode::Sherlock,
            _ => CodeMode::Code,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            CodeMode::Plan => "plan",
            CodeMode::Code => "code",
            CodeMode::Sherlock => "sherlock",
        }
    }
}

#[derive(Clone, Debug)]
pub struct AgentPrefixParts {
    pub static_system_block: String,
    pub dynamic_system_block: String,
}

fn truncate_utf8(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

pub fn build_code_system_blocks(
    mode: CodeMode,
    web_mode: WebMode,
    project: &CodeProject,
    projects: &CodeProjectStore,
    wiki: &CodeWikiStore,
    plan: &[PlanStep],
    plan_approved: bool,
) -> AgentPrefixParts {
    let mut static_sys = String::new();

    match mode {
        CodeMode::Plan => static_sys.push_str(
            "MODE: PLAN (read-only). Explore briefly (1-2 rounds max). If `list_dir` is empty, \
             this is a brand-new empty folder — DO NOT keep calling `list_dir`, `search_code`, \
             or `read_file` on nonexistent files! Immediately call `plan_update` ONCE with a \
             JSON array of `{\"title\": \"...\", \"status\": \"pending\", \"detail\": \"...\"}` \
             steps, then STOP calling tools and present your concise Markdown plan asking the \
             user to approve it.\n",
        ),
        CodeMode::Code => static_sys.push_str(
            "Code mode: autonomous turbo coding, read exact line ranges, surgical edits, \
             update plan, ALWAYS run `verify_cmd` or tests before finishing, log non-obvious \
             error lessons to `mistakes.md` via `code_wiki_write` without duplicates.\n",
        ),
        CodeMode::Sherlock => static_sys.push_str(
            "Sherlock mode: facts -> 4-5 hypotheses -> command tests -> eliminate -> \
             surgical fix -> verify -> log root cause to `mistakes.md`.\n",
        ),
    }

    static_sys.push_str(&render_qwen4_tools_block(&code_tools_json(
        mode == CodeMode::Plan,
        web_mode,
    )));

    if let Ok(env_map) = wiki.read_global_page("env_map") {
        if !env_map.trim().is_empty() {
            static_sys.push_str("\n\n## PC Environment\n");
            static_sys.push_str(&truncate_utf8(&env_map, 3500));
        }
    }

    if let Ok(m) = wiki.read_global_page("mistakes") {
        if !m.trim().is_empty() {
            static_sys.push_str("\n\n## Global Error Book\n");
            static_sys.push_str(&truncate_utf8(&m, 1500));
        }
    }
    if let Ok(m) = projects.read_project_wiki(&project.id, "mistakes") {
        if !m.trim().is_empty() {
            static_sys.push_str("\n\n## Project Error Book\n");
            static_sys.push_str(&truncate_utf8(&m, 1500));
        }
    }

    if let Ok(cm) = projects.read_project_wiki(&project.id, "code_map") {
        if !cm.trim().is_empty() {
            static_sys.push_str("\n\n## Project Code Map\n");
            static_sys.push_str(&truncate_utf8(&cm, 6000));
        }
    }
    if let Ok(arch) = projects.read_project_wiki(&project.id, "architecture") {
        if !arch.trim().is_empty() {
            static_sys.push_str("\n\n## Project Architecture\n");
            static_sys.push_str(&truncate_utf8(&arch, 2000));
        }
    }

    let skills_idx = wiki.skills_index_compact();
    if !skills_idx.trim().is_empty() {
        static_sys.push_str("\n\n## Available Skills (call skill_load(name) when needed)\n");
        static_sys.push_str(&skills_idx);
    }

    let mut dynamic_sys = format!(
        "Project: {}\nRoot: {}\nVerify: {}\nFull access: {}\n",
        project.name,
        project.root_path,
        project.verify_cmd,
        project.full_access
    );

    if !plan.is_empty() {
        dynamic_sys.push_str("\nPlan checklist:\n");
        for (i, step) in plan.iter().enumerate() {
            dynamic_sys.push_str(&format!("{}. [{}] {}\n", i + 1, step.status, step.title));
        }

        let active_idx = plan
            .iter()
            .position(|s| s.status == "in_progress")
            .or_else(|| plan.iter().position(|s| s.status == "pending"));

        if let Some(idx) = active_idx {
            dynamic_sys.push_str(&format!(
                "\n>>> ACTIVE STEP: {}. [{}] {}\n",
                idx + 1,
                plan[idx].status,
                plan[idx].title
            ));
            if let Some(next_idx) = plan[idx + 1..].iter().position(|s| s.status == "pending") {
                let next_idx = idx + 1 + next_idx;
                dynamic_sys.push_str(&format!(
                    ">>> NEXT STEP: {}. [{}] {}\n",
                    next_idx + 1,
                    plan[next_idx].status,
                    plan[next_idx].title
                ));
            }
        }

        dynamic_sys.push_str(&format!("Plan approved: {}\n", plan_approved));
    }

    AgentPrefixParts {
        static_system_block: static_sys,
        dynamic_system_block: dynamic_sys,
    }
}

#[derive(Clone, Debug)]
pub struct RoundToolTurn {
    pub assistant_raw: String,
    pub tool_outputs: Vec<(String, String)>,
}

pub fn align_prefix_tokens_4(tok_len: usize) -> Option<usize> {
    if tok_len >= 16 {
        Some((tok_len / 4) * 4)
    } else {
        None
    }
}

pub fn compact_old_tool_output(tool_name: &str, raw_output: &str, max_chars: usize) -> String {
    let total_chars = raw_output.chars().count();
    let first_line = raw_output.lines().next().unwrap_or("");
    let first_line_truncated = truncate_utf8(first_line, max_chars);
    format!(
        "[compacted {} ({} chars)]: {}",
        tool_name, total_chars, first_line_truncated
    )
}

pub fn build_code_agent_prompt(
    static_sys: &str,
    dynamic_sys: &str,
    history: &[CodeChatMsg],
    current_user_text: &str,
    current_user_images: usize,
    rounds: &[RoundToolTurn],
    thinking: bool,
    failed_then_passed_hint: bool,
) -> (String, String) {
    let frozen_prefix = format!("{IM_START}system\n{static_sys}");
    let mut full_prompt = String::with_capacity(frozen_prefix.len() + 4096);
    full_prompt.push_str(&frozen_prefix);
    full_prompt.push('\n');
    full_prompt.push_str(dynamic_sys);
    full_prompt.push_str(IM_END);
    full_prompt.push('\n');

    let recent_start = history.len().saturating_sub(12);
    for msg in &history[recent_start..] {
        full_prompt.push_str(&format!(
            "{}{}\n{}\n{}{}\n",
            IM_START,
            msg.role,
            truncate_utf8(&msg.content, 2500),
            IM_END,
            "\n"
        ));
    }

    let mut user_turn = String::new();
    for _ in 0..current_user_images {
        user_turn.push_str(VIS_TAG);
    }
    user_turn.push_str(current_user_text);
    full_prompt.push_str(&format!(
        "{}user\n{}{}{}\n",
        IM_START, user_turn, IM_END, "\n"
    ));

    for (idx, round) in rounds.iter().enumerate() {
        full_prompt.push_str(&format!(
            "{}assistant\n{}{}{}\n",
            IM_START, round.assistant_raw, IM_END, "\n"
        ));

        let is_old = idx + 2 < rounds.len();
        let mut tool_blocks = String::new();
        for (tname, tout) in &round.tool_outputs {
            let content = if is_old {
                compact_old_tool_output(tname, tout, 220)
            } else {
                truncate_utf8(tout, 4500)
            };
            tool_blocks.push_str(&format!(
                "{}tool_response\n<tool_name>{}</tool_name>\n{}{}{}\n",
                IM_START, tname, content, IM_END, "\n"
            ));
        }
        full_prompt.push_str(&tool_blocks);

        if failed_then_passed_hint && idx + 1 == rounds.len() {
            full_prompt.push_str(&format!(
                "{}system\nHint: log non-obvious root causes to mistakes.md via code_wiki_write.{}{}\n",
                IM_START, IM_END, "\n"
            ));
        }
    }

    let opener = if thinking {
        format!("{}assistant\n{}{}{}\n", IM_START, THINK_OPEN, THINK_CLOSE, "\n")
    } else {
        format!("{}assistant\n{}{}\n", IM_START, THINK_OPEN, "\n")
    };
    full_prompt.push_str(&opener);

    (full_prompt, frozen_prefix)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_align_prefix_tokens_4() {
        assert_eq!(align_prefix_tokens_4(15), None);
        assert_eq!(align_prefix_tokens_4(16), Some(16));
        assert_eq!(align_prefix_tokens_4(19), Some(16));
        assert_eq!(align_prefix_tokens_4(23), Some(20));
    }

    #[test]
    fn test_compact_old_tool_output() {
        let raw = "Первая строка\nВторая строка";
        let result = compact_old_tool_output("bash", raw, 10);
        assert_eq!(
            result,
            "[compacted bash (27 chars)]: Первая стр"
        );
    }

    #[test]
    fn test_build_code_agent_prompt() {
        let (full_prompt, frozen_prefix) = build_code_agent_prompt(
            "static",
            "dynamic",
            &[],
            "hello",
            0,
            &[
                RoundToolTurn {
                    assistant_raw: "a1".to_string(),
                    tool_outputs: vec![("t1".to_string(), "old_out".to_string())],
                },
                RoundToolTurn {
                    assistant_raw: "a2".to_string(),
                    tool_outputs: vec![("t2".to_string(), "mid_out".to_string())],
                },
                RoundToolTurn {
                    assistant_raw: "a3".to_string(),
                    tool_outputs: vec![("t3".to_string(), "new_out".to_string())],
                },
            ],
            true,
            false,
        );

        assert!(full_prompt.starts_with(&frozen_prefix));
        assert!(full_prompt.contains("[compacted t1 (7 chars)]: old_out"));
        assert!(full_prompt.contains("mid_out"));
        assert!(full_prompt.contains("new_out"));
    }
}
