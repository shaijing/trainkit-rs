use std::{env, path::PathBuf};

fn main() {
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
        .compile("can_autocast");
}
