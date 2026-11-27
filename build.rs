use std::{env, fs, path::PathBuf, process::Command, sync::Arc};

use cc::compile_commands::{CompileCommandCollector, json_compilation_database};

fn main() {
    let foreach_api = "cpp/torch/foreach/bridge.cpp";
    println!("cargo:rerun-if-changed={foreach_api}");
    println!("cargo:rerun-if-changed=cpp/torch/error.h");
    let autocast_source = "cpp/torch/amp/autocast.cpp";
    println!("cargo:rerun-if-changed={autocast_source}");
    let amp_unscale_source = "cpp/torch/amp/unscale.cpp";
    println!("cargo:rerun-if-changed={amp_unscale_source}");
    let cuda_bridge = "cpp/torch/cuda/bridge.cpp";
    println!("cargo:rerun-if-changed={cuda_bridge}");
    println!("cargo:rerun-if-changed=cpp/torch/cuda/stream.h");
    let fused_optim = "cpp/torch/optim/fused.cpp";
    println!("cargo:rerun-if-changed={fused_optim}");
    let inference_mode = "cpp/torch/autograd/inference_mode.cpp";
    println!("cargo:rerun-if-changed={inference_mode}");
    let backend_context = "cpp/torch/backends/context.cpp";
    println!("cargo:rerun-if-changed={backend_context}");
    let flash_bridge = "cpp/torch/kernels/flash_attention/bridge.cpp";
    println!("cargo:rerun-if-changed={flash_bridge}");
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
        .file(autocast_source)
        .file(amp_unscale_source)
        .file(foreach_api)
        .file(cuda_bridge)
        .file(fused_optim)
        .file(inference_mode)
        .file(backend_context)
        .file(flash_bridge);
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
