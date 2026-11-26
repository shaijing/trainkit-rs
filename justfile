set positional-arguments
set dotenv-load := true

tch_env := '''
export VIRTUAL_ENV="$PWD/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
libtorch="${LIBTORCH:?set LIBTORCH in .env}/lib"
nvidia="${TCH_NVIDIA_LIB_ROOT:?set TCH_NVIDIA_LIB_ROOT in .env}"
export LD_LIBRARY_PATH="$libtorch:$nvidia/cu13/lib:$nvidia/cudnn/lib:$nvidia/cusparselt/lib:$nvidia/nccl/lib:$nvidia/nvshmem/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Load the CUDA operator registrations even if the linker drops the dependency.
torch_preload="$libtorch/libtorch_cuda.so${LD_PRELOAD:+:$LD_PRELOAD}"
'''

# Run a tch-enabled target through Cargo.
run-tch *args:
    #!/usr/bin/env bash
    set -euo pipefail
    {{tch_env}}
    exec cargo run --features tch --config "target.'cfg(target_os = \"linux\")'.runner=['env','LD_PRELOAD=$torch_preload']" "$@"

# Build and run an example that embeds a CUDA Oxide kernel.
run-oxide example *args:
    #!/usr/bin/env bash
    set -euo pipefail
    example="$1"
    shift
    if [[ "${1:-}" == -- ]]; then
        shift
    fi

    features=()
    if [[ "$example" == tensor_add_tch ]]; then
        {{tch_env}}
        features=(--features tch)
    fi
    cargo oxide build -- --release --target-dir target --example "$example" "${features[@]}"
    if [[ "$example" == tensor_add_tch ]]; then
        export LD_PRELOAD="$torch_preload"
    fi
    exec "target/release/examples/$example" "$@"
