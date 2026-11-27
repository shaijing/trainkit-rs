use std::{
    env, fs, io,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};

use cc::compile_commands::{CompileCommandCollector, json_compilation_database};

fn collect_cpp_sources(dir: &Path, sources: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_dir() {
            collect_cpp_sources(&path, sources)?;
        } else if kind.is_file() && path.extension().is_some_and(|ext| ext == "cpp") {
            sources.push(path);
        }
    }
    Ok(())
}

fn main() {
    let cpp_dir = Path::new("cpp/torch");
    println!("cargo:rerun-if-changed={}", cpp_dir.display());
    let mut sources = Vec::new();
    collect_cpp_sources(cpp_dir, &mut sources).expect("discover C++ sources under cpp/torch");
    sources.sort();

    println!("cargo:rerun-if-env-changed=TRAINKIT_COMPILE_COMMANDS");
    let python = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join(".venv/bin/python");
    println!("cargo:rerun-if-changed={}", python.display());
    let torch = Command::new(&python)
        .args([
            "-I",
            "-c",
            "import torch; from torch.utils.cpp_extension import include_paths; print(int(torch.compiled_with_cxx11_abi())); print(torch.__file__); print(*include_paths(), sep='\\n')",
        ])
        .output()
        .expect("run .venv/bin/python (create the environment with uv sync --locked)");
    assert!(
        torch.status.success(),
        "query PyTorch in .venv (install dependencies with uv sync --locked): {}",
        String::from_utf8_lossy(&torch.stderr)
    );
    let torch = String::from_utf8(torch.stdout).expect("decode PyTorch configuration");
    let mut torch = torch.lines();
    let abi = torch.next().expect("read PyTorch C++ ABI");
    let torch_init = torch.next().expect("read PyTorch module path");
    println!("cargo:rerun-if-changed={torch_init}");

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        .define("_GLIBCXX_USE_CXX11_ABI", abi)
        .files(sources);
    for include in torch {
        build.flag("-isystem").flag(include);
    }

    if let Some(path) = env::var_os("TRAINKIT_COMPILE_COMMANDS") {
        let (collector, commands) = CompileCommandCollector::new();
        build.message_logger(Some(Arc::new(collector)));
        build.compile("can_autocast");
        fs::write(path, json_compilation_database(commands).to_string())
            .expect("write the C++ compilation database");
    } else {
        build.compile("can_autocast");
    }
}
