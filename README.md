# Trainkit

Install PyTorch and its CUDA userspace libraries into the project's `.venv`:

```sh
uv sync --locked
```

Run Cargo through the project environment so `torch-sys` can import PyTorch:

```sh
uv run --locked cargo check --lib
just compile-commands
```

Use `just run-tch` or `just run-oxide` to run examples with the libraries from
`.venv`. GPU execution requires a host NVIDIA driver.
