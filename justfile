set positional-arguments
set dotenv-load := true

# Run a tch-enabled target with the local CUDA 13 shared libraries.
run-tch *args:
    #!/usr/bin/env bash
    set -euo pipefail
    export VIRTUAL_ENV="$PWD/.venv"
    export PATH="$VIRTUAL_ENV/bin:$PATH"
    libtorch="${LIBTORCH:?set LIBTORCH in .env}/lib"
    nvidia="${TCH_NVIDIA_LIB_ROOT:?set TCH_NVIDIA_LIB_ROOT in .env}"
    export LD_LIBRARY_PATH="$libtorch:$nvidia/cu13/lib:$nvidia/cudnn/lib:$nvidia/cusparselt/lib:$nvidia/nccl/lib:$nvidia/nvshmem/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # Load the CUDA operator registrations even if the linker drops the dependency.
    exec cargo run --features tch --config "target.'cfg(target_os = \"linux\")'.runner=['env','LD_PRELOAD=$libtorch/libtorch_cuda.so${LD_PRELOAD:+:$LD_PRELOAD}']" "$@"
