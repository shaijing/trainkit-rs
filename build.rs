use std::{env, fs, path::PathBuf, sync::Arc};

use cc::compile_commands::{CompileCommandCollector, json_compilation_database};

fn main() {
    let foreach_api = "cpp/torch/foreach/bridge.cpp";
    println!("cargo:rerun-if-changed={foreach_api}");
    println!("cargo:rerun-if-changed=cpp/torch/foreach/error.h");
    let autocast_source = "cpp/torch/amp/autocast.cpp";
    println!("cargo:rerun-if-changed={autocast_source}");
    let flash_bridge = "cpp/torch/flash_attention/bridge.cpp";
    println!("cargo:rerun-if-changed={flash_bridge}");
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rerun-if-env-changed=LIBTORCH_CXX11_ABI");
    println!("cargo:rerun-if-env-changed=TRAINKIT_COMPILE_COMMANDS");
    let include = PathBuf::from(env::var_os("LIBTORCH").expect("set LIBTORCH")).join("include");
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        .flag("-isystem")
        .flag(&include)
        .include(include.join("torch/csrc/api/include"))
        .define(
            "_GLIBCXX_USE_CXX11_ABI",
            env::var("LIBTORCH_CXX11_ABI")
                .unwrap_or_else(|_| "1".into())
                .as_str(),
        )
        .file(autocast_source)
        .file(foreach_api)
        .file(flash_bridge);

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
