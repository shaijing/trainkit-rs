use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=examples/common/autocast.cpp");
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    if env::var_os("CARGO_FEATURE_TCH").is_some() {
        let include = PathBuf::from(env::var_os("LIBTORCH").expect("set LIBTORCH")).join("include");
        cc::Build::new()
            .cpp(true)
            .std("c++20")
            .flag("-isystem")
            .flag(include)
            .file("examples/common/autocast.cpp")
            .compile("can_autocast");
    }
}
