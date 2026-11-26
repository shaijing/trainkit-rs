use std::{env, path::PathBuf};

fn main() {
    let foreach_api = "src/torch/foreach/bridge.cpp";
    println!("cargo:rerun-if-changed={foreach_api}");
    println!("cargo:rerun-if-changed=src/torch/foreach/error.h");
    let autocast_source = "src/torch/amp/autocast.cpp";
    println!("cargo:rerun-if-changed={autocast_source}");
    let flash_bridge = "src/torch/flash_attention/bridge.cpp";
    println!("cargo:rerun-if-changed={flash_bridge}");
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rerun-if-env-changed=LIBTORCH_CXX11_ABI");
    let include = PathBuf::from(env::var_os("LIBTORCH").expect("set LIBTORCH")).join("include");
    cc::Build::new()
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
        .file(flash_bridge)
        .compile("can_autocast");
}
