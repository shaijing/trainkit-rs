set positional-arguments

# Run a tch-enabled target with the local CUDA 13 shared libraries.
run-tch *args:
    #!/usr/bin/env bash
    set -euo pipefail
    libtorch=/home/lingyu/.pytorch/libtorch-2.13.0-cu13/lib
    nvidia="${TCH_NVIDIA_LIB_ROOT:-/home/lingyu/ws/paperWS/iclr/code/.venv/lib/python3.13/site-packages/nvidia}"
    export LD_LIBRARY_PATH="$libtorch:$nvidia/cudnn/lib:$nvidia/cusparselt/lib:$nvidia/nccl/lib:$nvidia/nvshmem/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # Load the CUDA operator registrations even if the linker drops the dependency.
    exec cargo run --features tch --config "target.'cfg(target_os = \"linux\")'.runner=['env','LD_PRELOAD=$libtorch/libtorch_cuda.so${LD_PRELOAD:+:$LD_PRELOAD}']" "$@"
