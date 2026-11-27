set positional-arguments
set dotenv-load := true

python_env := '''
export VIRTUAL_ENV="$PWD/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
'''

tch_env := python_env + '''
torch_dir="$("$VIRTUAL_ENV/bin/python" -I -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent)')"
libtorch="$torch_dir/lib"
library_path="$libtorch"
for lib in "$torch_dir"/../nvidia/*/lib; do
    if [[ -d "$lib" ]]; then
        library_path="$library_path:$lib"
    fi
done
export LD_LIBRARY_PATH="$library_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Load the CUDA operator registrations even if the linker drops the dependency.
torch_preload="$libtorch/libtorch_cuda.so${LD_PRELOAD:+:$LD_PRELOAD}"
'''

# Run a tch-enabled target through Cargo.
run-tch *args:
    #!/usr/bin/env bash
    set -euo pipefail
    {{tch_env}}
    exec cargo run --config "target.'cfg(target_os = \"linux\")'.runner=['env','LD_PRELOAD=$torch_preload']" "$@"

# Build and run an example that embeds a CUDA Oxide kernel.
run-oxide example *args:
    #!/usr/bin/env bash
    set -euo pipefail
    example="$1"
    shift
    if [[ "${1:-}" == -- ]]; then
        shift
    fi

    {{tch_env}}
    cargo oxide build -- --release --target-dir target --example "$example"
    if [[ "$example" == tensor_add_tch || "$example" == flash_attention_tch || "$example" == qwen3_chat_tch ]]; then
        export LD_PRELOAD="$torch_preload"
    fi
    exec "target/release/examples/$example" "$@"

# Generate the C++ compilation database for clice.
compile-commands:
    #!/usr/bin/env bash
    set -euo pipefail
    {{python_env}}
    mkdir -p target
    database="$(mktemp "$PWD/target/.compile_commands.XXXXXX")"
    trap 'rm -f "$database"' EXIT
    TRAINKIT_COMPILE_COMMANDS="$database" cargo check --lib
    mv -f "$database" target/compile_commands.json
