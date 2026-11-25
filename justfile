set positional-arguments

# Train CIFAR-10 ResNet-18 on the CPU.
train-cpu *args:
    cargo run --release --example cifar10_resnet18 -- "$@"

# Train CIFAR-10 ResNet-18 on CUDA device 0.
train-cuda *args:
    PATH="/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda CUDARC_CUDA_VERSION=13040 cargo run --release --features cuda --example cifar10_resnet18 -- --cuda 0 "$@"

# Train CIFAR-10 ResNet-18 on CUDA device 0 with cuDNN.
train-cudnn *args:
    PATH="/usr/local/cuda/bin:$PATH" LIBRARY_PATH="$PWD/target/cudnn-runtime/nvidia/cudnn/lib${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$PWD/target/cudnn-runtime/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_HOME=/usr/local/cuda CUDARC_CUDA_VERSION=13040 cargo run --release --features cudnn --example cifar10_resnet18 -- --cuda 0 "$@"
