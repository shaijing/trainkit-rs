use std::{env, path::PathBuf};

fn main() {
    let foreach_api = "src/torch/foreach/bridge.cpp";
    println!("cargo:rerun-if-changed={foreach_api}");
    println!("cargo:rerun-if-changed=src/torch/foreach/error.h");
    let autocast_source = "src/torch/amp/autocast.cpp";
    let foreach_source = "src/torch/optim/foreach.cpp";
    println!("cargo:rerun-if-changed={foreach_source}");
    println!("cargo:rerun-if-changed={autocast_source}");
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    let include = PathBuf::from(env::var_os("LIBTORCH").expect("set LIBTORCH")).join("include");
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .flag("-isystem")
        .flag(include)
        .file(autocast_source)
        .file(foreach_source)
        .file(foreach_api)
        .compile("can_autocast");
}
