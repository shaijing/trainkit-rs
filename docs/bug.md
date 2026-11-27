# Known Bugs

## FlashAttention device compilation at low optimization levels

Two cuda-oxide compiler bugs affect Trainkit's FlashAttention kernels at `opt-level = 0`. The MIR importer first rejects literal operands stored in temporary locals. Once those operands import successfully, LLVM lowering can fail while computing a field address if Rust's debug pointer checks are enabled.

Trainkit works around both issues by setting `opt-level = 2` for the `trainkit` package in the Cargo development profile, which also applies to default test builds. The fixes were verified together in the cuda-rust fork on branch `fix/oxide-mir-atomic-ordering`. The literal import fix is in commit `753adf2ef`. The field-address fix was tested from the fork's working tree.

The excerpts below come from rustc's MIR before cuda-oxide imports it. Debug assertions were enabled in both builds. On the tested rustc 1.99.1 toolchain, Cargo's `opt-level = 0` defaults to MIR optimization level 1, and `opt-level = 2` defaults to MIR optimization level 2. These are separate settings.

### MIR import rejects literal atomic orderings and inline PTX strings

The forward persistent scheduler passes `AtomicOrdering::Relaxed` to `DeviceAtomicU32::fetch_add`. At `opt-level = 0`, rustc constructs the fieldless enum variant in a MIR local and passes that local to the call. It also assigns the backward kernel's inline PTX byte strings to locals before passing them to the marker call. The original importers expect direct `mir::Operand::Constant` operands and report `atomic ordering must be a compile-time constant` or `ptx_asm template must be a byte string literal`. At `opt-level = 2`, both call sites receive direct constant operands in the MIR.

In `forward_grid`, the ordering argument changes from `move _24` to a direct `const`. Paths and call successors are abbreviated.

```text
opt-level = 0
    _24 = AtomicOrdering::Relaxed
    _20 = DeviceAtomicU32::fetch_add(copy _21, const 1_u32, move _24)

opt-level = 2
    _18 = DeviceAtomicU32::fetch_add(move _19, const 1_u32, const AtomicOrdering::Relaxed)
```

In the backward kernel's `fused_add`, the same difference affects the PTX template, constraints, and options. The excerpts show the first three marker arguments.

```text
opt-level = 0
    _4 = const b"red.relaxed.gpu.global.add.f32 [$0], $1;"
    _5 = const b"l,f,~{memory}"
    _6 = const b""
    _3 = __ptx_asm_void_2(move _4, move _5, move _6, ...)

opt-level = 2
    _3 = __ptx_asm_void_2(
        const b"red.relaxed.gpu.global.add.f32 [$0], $1;",
        const b"l,f,~{memory}",
        const b"",
        ...
    )
```

The fork's fix resolves an initializer when a plain local is defined in the call's basic block and is used only by its assignment and the call. Atomic ordering accepts a fieldless enum constructor or a direct constant initializer. Inline PTX accepts a byte-string constant initializer. An ordering selected at runtime still produces a compile error.

[Forward scheduler](../src/kernels/flash_attention/lowp_kernel.rs) · [Backward inline PTX](../src/kernels/flash_attention/backward_kernel.rs) · [cuda-oxide atomic importer](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-oxide/crates/mir-importer/src/translator/terminator/intrinsics/atomic.rs) · [cuda-oxide PTX importer](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-oxide/crates/mir-importer/src/translator/terminator/intrinsics/asm.rs)

### Field-address lowering reads the wrong aggregate layout

With debug assertions enabled, the low-optimization MIR for `resolve_sequences` casts the `*const ForwardProblem` argument to `*const ()` and then to an integer for pointer checks. It later uses the original pointer to read `batch_size`, field index 6. Both pointer views lower to the same opaque LLVM `ptr`, so forwarding the cast's result merges the `*const ()` type into the same SSA value's conversion history. The original field-address lowering reads the most recent MIR pointee from that history and tries to find field 6 in the zero-field unit layout. It reports `field_addr index 6 out of bounds for struct with 0 fields`.

At `opt-level = 2`, the MIR converts the original pointer directly to an integer for the checks. At `opt-level = 0` with debug assertions disabled, the checks that generate the temporary pointer view are absent. Both configurations avoid the lowering failure after the literal import fix.

In `resolve_sequences`, `_2` is the `*const ForwardProblem` argument. The optimized MIR keeps the alignment and null checks and reuses the integer address computed from `_2`. The intermediate `*const ()` view is absent. Both versions still read field 6 through `_2`.

```text
opt-level = 0
    _62 = copy _2 as *const () (PtrToPtr)
    _63 = copy _62 as usize (Transmute)
    ... null check using _63 ...
    _17 = copy ((*_2).6: u32)

opt-level = 2
    _51 = copy _2 as usize (Transmute)
    ... alignment and null checks using _51 ...
    _17 = copy ((*_2).6: u32)
```

The field-address fix uses the operation's verified `aggregate_ty` attribute as its layout source. The MIR operation records this type from the original base pointer and verifies it before lowering. The regression test `field_addr_keeps_aggregate_layout_after_pointer_cast` lowers a projection after a cast to a pointer to a zero-sized type and checks that the generated LLVM GEP selects the original aggregate's second field.

[Field read in resolve_sequences](../src/kernels/flash_attention/metadata.rs#L269) · [Field-address verifier](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-oxide/crates/dialect-mir/src/ops/aggregate.rs) · [Field-address lowering](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-oxide/crates/mir-lower/src/convert/ops/aggregate/addressing.rs)

### Verification

Set `CUDA_OXIDE_SHOW_RUSTC_MIR=1` to dump rustc's MIR when device code is recompiled. Run the test command below with each optimization level to compare the importer inputs.

Use the LibTorch environment configured by the [Justfile](../justfile) and set `CUDA_OXIDE_BACKEND` to the absolute path of the backend built from the compiler revision under test. These commands override Trainkit's workaround and keep debug assertions enabled. Use the SM architecture of the test GPU. The results below used `sm_89` on an RTX 4070 Ti.

```sh
cargo oxide test --arch sm_89 -- --lib \
  --config profile.dev.package.trainkit.opt-level=0 \
  --config profile.dev.package.trainkit.debug-assertions=true
cargo oxide build --arch sm_89 -- --example flash_attention_split \
  --config profile.dev.package.trainkit.opt-level=0 \
  --config profile.dev.package.trainkit.debug-assertions=true
./target/debug/examples/flash_attention_split
```

| Compiler configuration | Result |
| --- | --- |
| Original backend, `opt-level = 0` | MIR import fails on a literal operand. |
| Literal import fix, `opt-level = 0`, debug assertions enabled | MIR import succeeds and field-address lowering fails. |
| Literal import fix, `opt-level = 0`, debug assertions disabled | 30 library tests pass and the GPU Split-KV regression passes. |
| Literal import fix, `opt-level = 2`, debug assertions enabled | 30 library tests pass. |
| Both fixes, `opt-level = 0`, debug assertions enabled | 30 library tests pass and the GPU Split-KV and persistent scheduler regressions pass. |

The compiler's 1,250 `mir-importer` tests passed with the literal import fix. All 353 `mir-lower` tests passed with the field-address fix. With the original lowering, the new regression test reproduced the zero-field layout error.

The Cargo workaround can be removed once Trainkit uses a backend containing both fixes and passes the debug-assertion verification above.
