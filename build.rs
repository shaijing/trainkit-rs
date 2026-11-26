use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=src/autocast.cpp");
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    let include = PathBuf::from(env::var_os("LIBTORCH").expect("set LIBTORCH")).join("include");
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .flag("-isystem")
        .flag(include)
        .file("src/autocast.cpp")
        .compile("can_autocast");
}
