use std::env;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

pub fn build_cargo_path_env() -> String {
    let path = env::var("PATH").unwrap_or_default();
    let userprofile = env::var("USERPROFILE").unwrap_or_default();

    if userprofile.is_empty() {
        return path;
    }

    let cargo_bin = format!(r"{}\{}.cargo\bin", userprofile, if cfg!(windows) { "\\" } else { "/" });
    let cargo_bin_lower = cargo_bin.to_lowercase();

    let already_in_path = path
        .split(if cfg!(windows) { ';' } else { ':' })
        .any(|p| p.trim().to_lowercase() == cargo_bin_lower);

    if already_in_path {
        path
    } else {
        format!("{}{}{}", cargo_bin, if cfg!(windows) { ";" } else { ":" }, path)
    }
}

fn run_probe(program: &str, args: &[&str], path_env: &str) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .env("PATH", path_env)
        .stdin(Stdio::null());

    match cmd.output() {
        Ok(out) if out.status.success() => String::from_utf8(out.stdout).ok(),
        _ => None,
    }
}

fn get_first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").trim().to_string()
}

fn get_last_two_non_empty(s: &str) -> String {
    let lines: Vec<&str> = s.lines().filter(|l| !l.trim().is_empty()).collect();
    let start = lines.len().saturating_sub(2);
    lines[start..].join("\n")
}

fn scan_python_pip(path_env: &str) -> String {
    let output = match run_probe("python", &["-m", "pip", "list", "--format=freeze"], path_env) {
        Some(s) => s,
        None => return "None".to_string(),
    };

    let key_libs = [
        "torch", "numpy", "scipy", "requests", "fastapi", "flask", "pytest", "pillow",
        "huggingface-hub", "transformers", "safetensors", "gguf", "cv2", "selenium", "playwright"
    ];

    let mut highlighted = Vec::new();
    let mut others = Vec::new();
    let mut total = 0;

    for line in output.lines() {
        if line.contains("==") {
            total += 1;
            let name = line.split("==").next().unwrap_or("").trim().to_lowercase();
            if key_libs.iter().any(|k| name == k.to_lowercase()) {
                highlighted.push(line.trim().to_string());
            } else {
                others.push(line.trim().to_string());
            }
        }
    }

    let mut result = highlighted;
    let remaining_space = 35usize.saturating_sub(result.len());
    for o in others.into_iter().take(remaining_space) {
        result.push(o);
    }

    format!("{}\nTotal packages: {}", result.join("\n"), total)
}

fn scan_venvs() -> Vec<String> {
    let mut found = Vec::new();
    let mut scan = |p: &Path| {
        if let Ok(entries) = fs::read_dir(p) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if name == ".venv" || name == "venv" {
                        if path.join("Scripts").join("python.exe").exists() {
                            found.push(path.display().to_string());
                        }
                    }
                }
            }
        }
    };

    if let Ok(cwd) = env::current_dir() {
        scan(&cwd);
    }
    if let Ok(up) = env::var("USERPROFILE") {
        scan(Path::new(&up));
    }
    found
}

pub fn format_env_markdown(
    os_ver: Option<String>,
    ps_ver: Option<String>,
    gpu: Option<String>,
    cuda: Option<String>,
    rustc: Option<String>,
    cargo: Option<String>,
    cargo_bin: Option<String>,
    py_ver: Option<String>,
    py_where: Option<String>,
    py_pip: Option<String>,
    py_venvs: Vec<String>,
    node_ver: Option<String>,
    npm_ver: Option<String>,
    node_where: Option<String>,
    git_ver: Option<String>,
    gh_ver: Option<String>,
    ffmpeg_ver: Option<String>,
    adb_ver: Option<String>,
) -> String {
    let mut md = String::new();
    md.push_str("## OS/Shell\n");
    md.push_str(&format!("- **Windows Version:** {}\n", os_ver.unwrap_or_else(|| "N/A".into())));
    md.push_str(&format!("- **PowerShell:** {}\n", ps_ver.unwrap_or_else(|| "N/A".into())));

    md.push_str("\n## GPU/CUDA\n");
    md.push_str(&format!("- **NVIDIA-SMI:** {}\n", gpu.unwrap_or_else(|| "N/A".into())));
    md.push_str(&format!("- **NVCC:**\n```\n{}\n```\n", cuda.unwrap_or_else(|| "N/A".into())));

    md.push_str("\n## Rust\n");
    md.push_str(&format!("- **rustc:** {}\n", rustc.unwrap_or_else(|| "N/A".into())));
    md.push_str(&format!("- **cargo:** {}\n", cargo.unwrap_or_else(|| "N/A".into())));
    md.push_str(&format!("- **Cargo Bin:** {}\n", cargo_bin.unwrap_or_else(|| "N/A".into())));

    md.push_str("\n## Python\n");
    md.push_str(&format!("- **Version:** {}\n", py_ver.unwrap_or_else(|| "N/A".into())));
    md.push_str(&format!("- **Location:** {}\n", py_where.unwrap_or_else(|| "N/A".into())));
    md.push_str(&format!("- **Pip Packages:**\n{}\n", py_pip.unwrap_or_else(|| "N/A".into())));
    if !py_venvs.is_empty() {
        md.push_str(&format!("- **Virtual Environments:**\n{}\n", py_venvs.join("\n")));
    }

    md.push_str("\n## Node\n");
    md.push_str(&format!("- **Node:** {}\n", node_ver.unwrap_or_else(|| "N/A".into())));
    md.push_str(&format!("- **npm:** {}\n", npm_ver.unwrap_or_else(|| "N/A".into())));
    md.push_str(&format!("- **Location:** {}\n", node_where.unwrap_or_else(|| "N/A".into())));

    md.push_str("\n## Tools\n");
    md.push_str(&format!("- **Git:** {}\n", git_ver.unwrap_or_else(|| "N/A".into())));
    md.push_str(&format!("- **GitHub CLI:** {}\n", gh_ver.unwrap_or_else(|| "N/A".into())));
    md.push_str(&format!("- **FFmpeg:** {}\n", ffmpeg_ver.unwrap_or_else(|| "N/A".into())));
    md.push_str(&format!("- **ADB:** {}\n", adb_ver.unwrap_or_else(|| "N/A".into())));

    md.push_str("\n## Windows PowerShell 5.1 Rules\n");
    md.push_str("- Never use `&&` or `||`.\n");
    md.push_str("- Use `;` followed by `if ($LASTEXITCODE -eq 0)`.\n");
    md.push_str("- Prepend `$env:PATH = \"$env:USERPROFILE\\.cargo\\bin;$env:PATH\"`.\n");
    md.push_str("- Use PowerShell cmdlets (e.g., `Get-ChildItem`) instead of POSIX flags.\n");

    md
}

pub fn scan_pc_environment() -> String {
    let path_env = build_cargo_path_env();
    let userprofile = env::var("USERPROFILE").unwrap_or_default();
    let cargo_bin_path = if userprofile.is_empty() {
        None
    } else {
        let p = Path::new(&userprofile).join(".cargo").join("bin");
        if p.exists() { Some(p.display().to_string()) } else { None }
    };

    let os_ver = run_probe("cmd", &["/C", "ver"], &path_env);
    let ps_ver = run_probe("powershell", &["-NoProfile", "-Command", "$PSVersionTable.PSVersion.ToString()"], &path_env);
    let gpu = run_probe("nvidia-smi", &["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], &path_env);
    let cuda = run_probe("nvcc", &["--version"], &path_env).map(|s| get_last_two_non_empty(&s));
    let rustc = run_probe("rustc", &["--version"], &path_env);
    let cargo = run_probe("cargo", &["--version"], &path_env);
    let py_ver = run_probe("python", &["--version"], &path_env);
    let py_where = run_probe("where.exe", &["python"], &path_env);
    let py_pip = Some(scan_python_pip(&path_env));
    let py_venvs = scan_venvs();
    let node_ver = run_probe("node", &["--version"], &path_env);
    let npm_ver = run_probe("npm", &["--version"], &path_env);
    let node_where = run_probe("where.exe", &["node"], &path_env);
    let git_ver = run_probe("git", &["--version"], &path_env);
    let gh_ver = run_probe("gh", &["--version"], &path_env).map(|s| get_first_line(&s));
    let ffmpeg_ver = run_probe("ffmpeg", &["-version"], &path_env).map(|s| get_first_line(&s));
    let adb_ver = run_probe("adb", &["version"], &path_env).map(|s| get_first_line(&s));

    format_env_markdown(
        os_ver, ps_ver, gpu, cuda, rustc, cargo, cargo_bin_path,
        py_ver, py_where, py_pip, py_venvs, node_ver, npm_ver, node_where,
        git_ver, gh_ver, ffmpeg_ver, adb_ver,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_cargo_path_env_nonempty() {
        let p = build_cargo_path_env();
        assert!(!p.is_empty());
    }

    #[test]
    fn test_format_env_markdown_rules_and_sections() {
        let md = format_env_markdown(
            Some("Windows 11".into()),
            Some("5.1".into()),
            Some("RTX 4060, 8188 MiB".into()),
            Some("CUDA 12.6".into()),
            Some("rustc 1.85".into()),
            Some("cargo 1.85".into()),
            Some(r"C:\Users\Test\.cargo\bin".into()),
            Some("Python 3.12".into()),
            Some(r"C:\Python312\python.exe".into()),
            Some("torch==2.11".into()),
            vec![],
            Some("v22.0".into()),
            Some("10.0".into()),
            Some(r"C:\nodejs\node.exe".into()),
            Some("git 2.47".into()),
            None,
            None,
            None,
        );
        assert!(md.contains("## Windows PowerShell 5.1 Rules"));
        assert!(md.contains("$LASTEXITCODE"));
        assert!(md.contains("## GPU/CUDA"));
        assert!(md.contains("## Rust"));
        assert!(md.contains("## Python"));
    }
}
