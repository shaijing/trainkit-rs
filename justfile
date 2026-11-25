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

# Train CIFAR-10 ResNet-18 on the CPU.
train-cpu *args:
    cargo run --release --example cifar10_resnet18 -- "$@"

# Train CIFAR-10 ResNet-18 on CUDA device 0.
train-cuda *args:
    PATH="/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda CUDARC_CUDA_VERSION=13040 cargo run --release --features cuda --example cifar10_resnet18 -- --cuda 0 "$@"

# Train CIFAR-10 ResNet-18 on CUDA device 0 with cuDNN.
train-cudnn *args:
    PATH="/usr/local/cuda/bin:$PATH" LIBRARY_PATH="$PWD/target/cudnn-runtime/nvidia/cudnn/lib${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$PWD/target/cudnn-runtime/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_HOME=/usr/local/cuda CUDARC_CUDA_VERSION=13040 cargo run --release --features cudnn --example cifar10_resnet18 -- --cuda 0 "$@"
