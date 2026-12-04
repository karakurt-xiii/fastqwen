use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_msvc_host_x64() -> Option<PathBuf> {
    let roots = [
        r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC",
    ];
    for root in roots {
        let p = Path::new(root);
        if let Ok(entries) = std::fs::read_dir(p) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir())
                .collect();
            // Prefer older/more CUDA-compatible 14.44 over 14.51 if both exist
            dirs.sort();
            for d in dirs {
                let cl = d.join("bin").join("Hostx64").join("x64").join("cl.exe");
                if cl.exists() {
                    return Some(d.join("bin").join("Hostx64").join("x64"));
                }
            }
        }
    }
    None
}

fn find_vcvars64() -> Option<PathBuf> {
    let candidates = [
        r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn run_in_vcvars(out_dir: &Path, vcvars: &Path, cmd_str: &str) {
    let bat = out_dir.join("build_step.bat");
    let content = format!(
        "@echo off\r\ncall \"{}\" -vcvars_ver=14.44 >nul\r\n{}\r\n",
        vcvars.display(),
        cmd_str
    );
    std::fs::write(&bat, content).expect("failed to write build_step.bat");
    let status = Command::new("cmd")
        .args(["/C", bat.to_str().unwrap()])
        .status()
        .expect("failed to invoke cmd");
    if !status.success() {
        panic!("Build command failed: {}", cmd_str);
    }
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let cuda_root = env::var("CUDA_PATH")
        .unwrap_or_else(|_| r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4".to_string());
    let vcvars = find_vcvars64().expect("vcvars64.bat not found");
    let _msvc_bin = find_msvc_host_x64().expect("cl.exe not found");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");

    // Collect CUDA .cu files (skip legacy gemma4_kernels.cu)
    let cuda_dir = manifest_dir.join("kernels").join("cuda");
    let mut cuda_objs = Vec::new();
    if cuda_dir.exists() {
        for entry in std::fs::read_dir(&cuda_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) == Some("cu") {
                let stem = path.file_stem().unwrap().to_str().unwrap();
                if stem == "gemma4_kernels" {
                    continue;
                }
                println!("cargo:rerun-if-changed={}", path.display());
                let obj = out_dir.join(format!("cuda_{}.obj", stem));
                let nvcc = Path::new(&cuda_root).join("bin").join("nvcc.exe");
                let cmd = format!(
                    "\"{}\" -c \"{}\" -o \"{}\" -arch=sm_89 -O3 --use_fast_math -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xcompiler \"/O2 /MD /EHsc\" -I\"{}\"",
                    nvcc.display(),
                    path.display(),
                    obj.display(),
                    cuda_dir.display(),
                );
                run_in_vcvars(&out_dir, &vcvars, &cmd);
                cuda_objs.push(obj);
            }
        }
    }

    // Collect CPU .cpp files
    let cpu_dir = manifest_dir.join("kernels").join("cpu");
    let mut cpu_objs = Vec::new();
    if cpu_dir.exists() {
        for entry in std::fs::read_dir(&cpu_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) == Some("cpp") {
                println!("cargo:rerun-if-changed={}", path.display());
                let stem = path.file_stem().unwrap().to_str().unwrap();
                let obj = out_dir.join(format!("cpu_{}.obj", stem));
                let cmd = format!(
                    "cl.exe /c /nologo /O2 /Oi /Ot /arch:AVX2 /fp:fast /MD /EHsc /std:c++20 /I\"{}\" /Fo\"{}\" \"{}\"",
                    cpu_dir.display(),
                    obj.display(),
                    path.display(),
                );
                run_in_vcvars(&out_dir, &vcvars, &cmd);
                cpu_objs.push(obj);
            }
        }
    }

    // Pack all objects into fastqwen_kernels.lib
    let mut all_objs = Vec::new();
    all_objs.extend(cuda_objs);
    all_objs.extend(cpu_objs);

    if !all_objs.is_empty() {
        let lib_path = out_dir.join("fastqwen_kernels.lib");
        let obj_args: Vec<String> = all_objs
            .iter()
            .map(|p| format!("\"{}\"", p.display()))
            .collect();
        let cmd = format!(
            "lib.exe /nologo /OUT:\"{}\" {}",
            lib_path.display(),
            obj_args.join(" ")
        );
        run_in_vcvars(&out_dir, &vcvars, &cmd);

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=fastqwen_kernels");
    }

    let cuda_lib = Path::new(&cuda_root).join("lib").join("x64");
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cuda");
}
