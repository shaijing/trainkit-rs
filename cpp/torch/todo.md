# ATen 算子绑定待办

以本地 PyTorch 源码 `205e1e1`（`2.16.0a0`）的 `aten/src/ATen/native/native_functions.yaml` 为清单，对照 `torch-sys 0.26.0` 的 C++ 包装和 Rust FFI。项目当前链接 LibTorch `2.13.0+cu130`。

| 覆盖情况 | 重载数 |
| --- | ---: |
| YAML 显式声明 | 2,597 |
| 匹配到 torch-sys 导出 | 2,268 |
| 未匹配到 torch-sys 导出 | 329 |
| 未导出且 LibTorch 2.13 有对应 ATen 头文件 | 312 |
| 未导出且 LibTorch 2.13 无对应 ATen 头文件或 schema | 17 |

统计按算子名和精确重载名进行，未计入 YAML 的 `autogen` 派生项。同名重载的签名可能随版本变化，已导出的包装也可能固定部分可选参数。ATen 头文件存在只说明有可对照的 C++ 声明，具体设备和 dtype 的支持情况需要验证。

## 后续候选

| 方向 | 仍可补的入口 | TrainKit 已有能力 |
| --- | --- | --- |
| Attention | 低层 cuDNN / efficient forward、overrideable SDPA 等其余重载见下表 | [Rust Attention 接口](../../src/torch/nn/attention.rs)覆盖自动分派、后端查询、math、CPU Flash、CUDA Flash / cuDNN 直调、quantized Flash 两个前向重载，以及 efficient 前向和反向。Quantized Flash 需要 LibTorch 注册兼容实现，例如 FA3。 |
| Fused 优化器 | `_fused_adagrad_` 和带 Tensor 学习率的 Adam、AdamW、SGD 重载 | Adam、AdamW、SGD 的标量学习率路径 |
| 显式 Generator | `randint_like` 等其余显式 Generator 重载见下表 | 已支持 `randperm`、`rand_like`、`randn_like`，以及 `rand`、`randn`、`randint`、`randperm` 和两个 like 算子的 Generator out 重载。 [Rust Generator](../../src/torch/random.rs) |
| 线代与稀疏 | `linalg_vector_norm`、`linalg_matrix_norm`、`linalg__powsum`、`_sparse_mm_reduce_impl_backward` 和 `_sparse_semi_structured_addmm` | 可按重载补齐 |
| Foreach | 逐项核对 `Scalar`、`Tensor` 和 `out` 等重载 | 清单中有 147 条属于现有 foreach 桥接的算子家族 |

## 未匹配到 torch-sys 导出的完整清单

行号对应 `205e1e1` 的 `native_functions.yaml`。TrainKit 标记分为三种。

- **同重载**表示调用了同一个 ATen 重载，Rust 包装可能只开放部分参数。
- **等效采样**表示可通过独立 Generator 与原地采样完成相同的常用操作。
- **Foreach 家族**表示仓库已有这个算子家族的桥接，具体重载需逐项核对。

空白表示本次对照未识别到对应的 TrainKit 桥接。

### LibTorch 2.13 有对应 ATen 头文件（312）

| YAML 行号 | ATen schema | TrainKit |
| ---: | --- | --- |
| 10451 | `_amp_foreach_non_finite_check_and_unscale_(Tensor(a!)[] self, Tensor(b!) found_inf, Tensor inv_scale) -> ()` | 同重载 |
| 150 | `_assert_async(Tensor self) -> ()` |  |
| 157 | `_assert_async.msg(Tensor self, str assert_msg) -> ()` |  |
| 41 | `_backward(Tensor self, Tensor[] inputs, Tensor? gradient=None, bool? retain_graph=None, bool create_graph=False) -> ()` |  |
| 1091 | `_batch_norm_impl_index(Tensor input, Tensor? weight, Tensor? bias, Tensor? running_mean, Tensor? running_var, bool training, float momentum, float eps, bool cudnn_enabled) -> (Tensor, Tensor, Tensor, Tensor, int)` |  |
| 1094 | `_batch_norm_impl_index_backward(int impl_index, Tensor input, Tensor grad_output, Tensor? weight, Tensor? running_mean, Tensor? running_var, Tensor? save_mean, Tensor? save_var_transform, bool train, float eps, bool[3] output_mask, Tensor reservedSpace) -> (Tensor, Tensor, Tensor)` |  |
| 4526 | `_cdist_forward(Tensor x1, Tensor x2, float p, int? compute_mode) -> Tensor` |  |
| 7859 | `_choose_qparams_per_tensor(Tensor self, bool reduce_range=False) -> (float, int)` |  |
| 1711 | `_convolution_double_backward(Tensor? ggI, Tensor? ggW, Tensor? ggb, Tensor gO, Tensor weight, Tensor self, SymInt[] stride, SymInt[] padding, SymInt[] dilation, bool transposed, SymInt[] output_padding, SymInt groups, bool[3] output_mask) -> (Tensor, Tensor, Tensor)` |  |
| 15404 | `_cudnn_attention_forward(Tensor query, Tensor key, Tensor value, Tensor? attn_bias, Tensor? cum_seq_q, Tensor? cum_seq_k, SymInt max_q, SymInt max_k, bool compute_log_sumexp, float dropout_p=0.0, bool is_causal=False, bool return_debug_mask=False, *, float? scale=None, Tensor? seqused_k=None, Tensor? block_table=None) -> (Tensor output, Tensor logsumexp, Tensor cum_seq_q, Tensor cum_seq_k, SymInt max_q, SymInt max_k, Tensor philox_seed, Tensor philox_offset, Tensor debug_attn_mask)` |  |
| 242 | `_cudnn_rnn_backward(Tensor input, Tensor[] weight, int weight_stride0, Tensor weight_buf, Tensor hx, Tensor? cx, Tensor output, Tensor? grad_output, Tensor? grad_hy, Tensor? grad_cy, int mode, SymInt hidden_size, SymInt proj_size, int num_layers, bool batch_first, float dropout, bool train, bool bidirectional, SymInt[] batch_sizes, Tensor? dropout_state, Tensor reserve, bool[4] output_mask) -> (Tensor, Tensor, Tensor, Tensor[])` |  |
| 3016 | `_cufft_clear_plan_cache(DeviceIndex device_index) -> ()` |  |
| 3012 | `_cufft_get_plan_cache_max_size(DeviceIndex device_index) -> int` |  |
| 3010 | `_cufft_get_plan_cache_size(DeviceIndex device_index) -> int` |  |
| 3014 | `_cufft_set_plan_cache_max_size(DeviceIndex device_index, int max_size) -> ()` |  |
| 1938 | `_cummax_helper(Tensor self, Tensor(a!) values, Tensor(b!) indices, int dim) -> ()` |  |
| 1957 | `_cummin_helper(Tensor self, Tensor(a!) values, Tensor(b!) indices, int dim) -> ()` |  |
| 15392 | `_efficient_attention_forward(Tensor query, Tensor key, Tensor value, Tensor? bias, Tensor? cu_seqlens_q, Tensor? cu_seqlens_k, SymInt? max_seqlen_q, SymInt? max_seqlen_k, float dropout_p, int custom_mask_type, bool compute_log_sumexp=False, *, float? scale=None, Tensor? seqlen_k=None, int? window_size=None) -> (Tensor output, Tensor logsumexp, Tensor philox_seed, Tensor philox_offset, SymInt max_seqlen_batch_q, SymInt max_seqlen_batch_k)` |  |
| 15365 | `_flash_attention_forward(Tensor query, Tensor key, Tensor value, Tensor? cum_seq_q, Tensor? cum_seq_k, SymInt max_q, SymInt max_k, float dropout_p, bool is_causal, bool return_debug_mask, *, float? scale=None, SymInt? window_size_left=None, SymInt? window_size_right=None, Tensor? seqused_k=None, Tensor? alibi_slopes=None, Tensor? block_table=None, int? num_splits=None) -> (Tensor output, Tensor softmax_logsumexp, Tensor rng_state, Tensor unused, Tensor debug_attn_mask)` | 同重载 |
| 15378 | `_flash_attention_forward.quantized(Tensor query, Tensor key, Tensor value, Tensor? cum_seq_q, Tensor? cum_seq_k, SymInt max_q, SymInt max_k, float dropout_p, bool is_causal, bool return_debug_mask, Tensor? q_descale, Tensor? k_descale, Tensor? v_descale, *, float? scale=None, SymInt? window_size_left=None, SymInt? window_size_right=None, Tensor? seqused_k=None, Tensor? alibi_slopes=None) -> (Tensor output, Tensor softmax_logsumexp, Tensor rng_state, Tensor unused, Tensor debug_attn_mask)` | 同重载 |
| 11062 | `_foreach_abs(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11071 | `_foreach_abs_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11081 | `_foreach_acos(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11089 | `_foreach_acos_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 10500 | `_foreach_add.List(Tensor[] self, Tensor[] other, *, Scalar alpha=1) -> Tensor[]` | Foreach 家族 |
| 10482 | `_foreach_add.Scalar(Tensor[] self, Scalar scalar) -> Tensor[]` | Foreach 家族 |
| 10519 | `_foreach_add.ScalarList(Tensor[] self, Scalar[] scalars) -> Tensor[]` | Foreach 家族 |
| 10536 | `_foreach_add.Tensor(Tensor[] self, Tensor other, *, Scalar alpha=1) -> Tensor[]` | Foreach 家族 |
| 10509 | `_foreach_add_.List(Tensor(a!)[] self, Tensor[] other, *, Scalar alpha=1) -> ()` | Foreach 家族 |
| 10490 | `_foreach_add_.Scalar(Tensor(a!)[] self, Scalar scalar) -> ()` | Foreach 家族 |
| 10527 | `_foreach_add_.ScalarList(Tensor(a!)[] self, Scalar[] scalars) -> ()` | Foreach 家族 |
| 10544 | `_foreach_add_.Tensor(Tensor(a!)[] self, Tensor other, *, Scalar alpha=1) -> ()` | Foreach 家族 |
| 10958 | `_foreach_addcdiv.Scalar(Tensor[] self, Tensor[] tensor1, Tensor[] tensor2, Scalar value=1) -> Tensor[]` | Foreach 家族 |
| 10966 | `_foreach_addcdiv.ScalarList(Tensor[] self, Tensor[] tensor1, Tensor[] tensor2, Scalar[] scalars) -> Tensor[]` | Foreach 家族 |
| 10974 | `_foreach_addcdiv.Tensor(Tensor[] self, Tensor[] tensor1, Tensor[] tensor2, Tensor scalars) -> Tensor[]` | Foreach 家族 |
| 10982 | `_foreach_addcdiv_.Scalar(Tensor(a!)[] self, Tensor[] tensor1, Tensor[] tensor2, Scalar value=1) -> ()` | Foreach 家族 |
| 10991 | `_foreach_addcdiv_.ScalarList(Tensor(a!)[] self, Tensor[] tensor1, Tensor[] tensor2, Scalar[] scalars) -> ()` | Foreach 家族 |
| 11000 | `_foreach_addcdiv_.Tensor(Tensor(a!)[] self, Tensor[] tensor1, Tensor[] tensor2, Tensor scalars) -> ()` | Foreach 家族 |
| 11009 | `_foreach_addcmul.Scalar(Tensor[] self, Tensor[] tensor1, Tensor[] tensor2, Scalar value=1) -> Tensor[]` | Foreach 家族 |
| 11018 | `_foreach_addcmul.ScalarList(Tensor[] self, Tensor[] tensor1, Tensor[] tensor2, Scalar[] scalars) -> Tensor[]` | Foreach 家族 |
| 11026 | `_foreach_addcmul.Tensor(Tensor[] self, Tensor[] tensor1, Tensor[] tensor2, Tensor scalars) -> Tensor[]` | Foreach 家族 |
| 11034 | `_foreach_addcmul_.Scalar(Tensor(a!)[] self, Tensor[] tensor1, Tensor[] tensor2, Scalar value=1) -> ()` | Foreach 家族 |
| 11044 | `_foreach_addcmul_.ScalarList(Tensor(a!)[] self, Tensor[] tensor1, Tensor[] tensor2, Scalar[] scalars) -> ()` | Foreach 家族 |
| 11053 | `_foreach_addcmul_.Tensor(Tensor(a!)[] self, Tensor[] tensor1, Tensor[] tensor2, Tensor scalars) -> ()` | Foreach 家族 |
| 11098 | `_foreach_asin(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11106 | `_foreach_asin_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11115 | `_foreach_atan(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11123 | `_foreach_atan_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11132 | `_foreach_ceil(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11140 | `_foreach_ceil_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 10767 | `_foreach_clamp_max.List(Tensor[] self, Tensor[] other) -> Tensor[]` | Foreach 家族 |
| 10750 | `_foreach_clamp_max.Scalar(Tensor[] self, Scalar scalar) -> Tensor[]` | Foreach 家族 |
| 10784 | `_foreach_clamp_max.ScalarList(Tensor[] self, Scalar[] scalars) -> Tensor[]` | Foreach 家族 |
| 10775 | `_foreach_clamp_max_.List(Tensor(a!)[] self, Tensor[] other) -> ()` | Foreach 家族 |
| 10758 | `_foreach_clamp_max_.Scalar(Tensor(a!)[] self, Scalar scalar) -> ()` | Foreach 家族 |
| 10792 | `_foreach_clamp_max_.ScalarList(Tensor(a!)[] self, Scalar[] scalars) -> ()` | Foreach 家族 |
| 10818 | `_foreach_clamp_min.List(Tensor[] self, Tensor[] other) -> Tensor[]` | Foreach 家族 |
| 10801 | `_foreach_clamp_min.Scalar(Tensor[] self, Scalar scalar) -> Tensor[]` | Foreach 家族 |
| 10835 | `_foreach_clamp_min.ScalarList(Tensor[] self, Scalar[] scalars) -> Tensor[]` | Foreach 家族 |
| 10826 | `_foreach_clamp_min_.List(Tensor(a!)[] self, Tensor[] other) -> ()` | Foreach 家族 |
| 10809 | `_foreach_clamp_min_.Scalar(Tensor(a!)[] self, Scalar scalar) -> ()` | Foreach 家族 |
| 10843 | `_foreach_clamp_min_.ScalarList(Tensor(a!)[] self, Scalar[] scalars) -> ()` | Foreach 家族 |
| 11723 | `_foreach_clone(Tensor[] self, *, MemoryFormat? memory_format=None) -> Tensor[]` | Foreach 家族 |
| 11741 | `_foreach_copy(Tensor[] self, Tensor[] src, bool non_blocking=False) -> Tensor[] self_out` | Foreach 家族 |
| 11731 | `_foreach_copy_(Tensor(a!)[] self, Tensor[] src, bool non_blocking=False) -> ()` | Foreach 家族 |
| 11149 | `_foreach_cos(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11157 | `_foreach_cos_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11166 | `_foreach_cosh(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11174 | `_foreach_cosh_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 10695 | `_foreach_div.List(Tensor[] self, Tensor[] other) -> Tensor[]` | Foreach 家族 |
| 10678 | `_foreach_div.Scalar(Tensor[] self, Scalar scalar) -> Tensor[]` | Foreach 家族 |
| 10714 | `_foreach_div.ScalarList(Tensor[] self, Scalar[] scalars) -> Tensor[]` | Foreach 家族 |
| 10731 | `_foreach_div.Tensor(Tensor[] self, Tensor other) -> Tensor[]` | Foreach 家族 |
| 10704 | `_foreach_div_.List(Tensor(a!)[] self, Tensor[] other) -> ()` | Foreach 家族 |
| 10686 | `_foreach_div_.Scalar(Tensor(a!)[] self, Scalar scalar) -> ()` | Foreach 家族 |
| 10722 | `_foreach_div_.ScalarList(Tensor(a!)[] self, Scalar[] scalars) -> ()` | Foreach 家族 |
| 10740 | `_foreach_div_.Tensor(Tensor(a!)[] self, Tensor other) -> ()` | Foreach 家族 |
| 11183 | `_foreach_erf(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11191 | `_foreach_erf_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11200 | `_foreach_erfc(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11208 | `_foreach_erfc_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11217 | `_foreach_exp(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11225 | `_foreach_exp_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11234 | `_foreach_expm1(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11242 | `_foreach_expm1_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11251 | `_foreach_floor(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11259 | `_foreach_floor_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11268 | `_foreach_frac(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11276 | `_foreach_frac_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11285 | `_foreach_lerp.List(Tensor[] self, Tensor[] tensors1, Tensor[] weights) -> Tensor[]` | Foreach 家族 |
| 11302 | `_foreach_lerp.Scalar(Tensor[] self, Tensor[] tensors1, Scalar weight) -> Tensor[]` | Foreach 家族 |
| 11319 | `_foreach_lerp.ScalarList(Tensor[] self, Tensor[] tensors1, Scalar[] weight) -> Tensor[]` | Foreach 家族 |
| 11293 | `_foreach_lerp_.List(Tensor(a!)[] self, Tensor[] tensors1, Tensor[] weights) -> ()` | Foreach 家族 |
| 11310 | `_foreach_lerp_.Scalar(Tensor(a!)[] self, Tensor[] tensors1, Scalar weight) -> ()` | Foreach 家族 |
| 11327 | `_foreach_lerp_.ScalarList(Tensor(a!)[] self, Tensor[] tensors1, Scalar[] weight) -> ()` | Foreach 家族 |
| 11336 | `_foreach_lgamma(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11344 | `_foreach_lgamma_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11353 | `_foreach_log(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11370 | `_foreach_log10(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11378 | `_foreach_log10_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11387 | `_foreach_log1p(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11395 | `_foreach_log1p_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11404 | `_foreach_log2(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11412 | `_foreach_log2_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11361 | `_foreach_log_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11421 | `_foreach_max(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 10872 | `_foreach_maximum.List(Tensor[] self, Tensor[] other) -> Tensor[]` | Foreach 家族 |
| 10853 | `_foreach_maximum.Scalar(Tensor[] self, Scalar scalar) -> Tensor[]` | Foreach 家族 |
| 10890 | `_foreach_maximum.ScalarList(Tensor[] self, Scalar[] scalars) -> Tensor[]` | Foreach 家族 |
| 10880 | `_foreach_maximum_.List(Tensor(a!)[] self, Tensor[] other) -> ()` | Foreach 家族 |
| 10861 | `_foreach_maximum_.Scalar(Tensor(a!)[] self, Scalar scalar) -> ()` | Foreach 家族 |
| 10898 | `_foreach_maximum_.ScalarList(Tensor(a!)[] self, Scalar[] scalars) -> ()` | Foreach 家族 |
| 10924 | `_foreach_minimum.List(Tensor[] self, Tensor[] other) -> Tensor[]` | Foreach 家族 |
| 10907 | `_foreach_minimum.Scalar(Tensor[] self, Scalar scalar) -> Tensor[]` | Foreach 家族 |
| 10941 | `_foreach_minimum.ScalarList(Tensor[] self, Scalar[] scalars) -> Tensor[]` | Foreach 家族 |
| 10932 | `_foreach_minimum_.List(Tensor(a!)[] self, Tensor[] other) -> ()` | Foreach 家族 |
| 10915 | `_foreach_minimum_.Scalar(Tensor(a!)[] self, Scalar scalar) -> ()` | Foreach 家族 |
| 10949 | `_foreach_minimum_.ScalarList(Tensor(a!)[] self, Scalar[] scalars) -> ()` | Foreach 家族 |
| 11748 | `_foreach_mm(Tensor[] self, Tensor[] mat2) -> Tensor[]` | Foreach 家族 |
| 10623 | `_foreach_mul.List(Tensor[] self, Tensor[] other) -> Tensor[]` | Foreach 家族 |
| 10605 | `_foreach_mul.Scalar(Tensor[] self, Scalar scalar) -> Tensor[]` | Foreach 家族 |
| 10642 | `_foreach_mul.ScalarList(Tensor[] self, Scalar[] scalars) -> Tensor[]` | Foreach 家族 |
| 10659 | `_foreach_mul.Tensor(Tensor[] self, Tensor other) -> Tensor[]` | Foreach 家族 |
| 10632 | `_foreach_mul_.List(Tensor(a!)[] self, Tensor[] other) -> ()` | Foreach 家族 |
| 10613 | `_foreach_mul_.Scalar(Tensor(a!)[] self, Scalar scalar) -> ()` | Foreach 家族 |
| 10650 | `_foreach_mul_.ScalarList(Tensor(a!)[] self, Scalar[] scalars) -> ()` | Foreach 家族 |
| 10668 | `_foreach_mul_.Tensor(Tensor(a!)[] self, Tensor other) -> ()` | Foreach 家族 |
| 11430 | `_foreach_neg(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11438 | `_foreach_neg_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11447 | `_foreach_norm.Scalar(Tensor[] self, Scalar ord=2, ScalarType? dtype=None) -> Tensor[]` | Foreach 家族 |
| 11467 | `_foreach_pow.List(Tensor[] self, Tensor[] exponent) -> Tensor[]` | Foreach 家族 |
| 11475 | `_foreach_pow.Scalar(Tensor[] self, Scalar exponent) -> Tensor[]` | Foreach 家族 |
| 11491 | `_foreach_pow.ScalarAndTensor(Scalar self, Tensor[] exponent) -> Tensor[]` | Foreach 家族 |
| 11483 | `_foreach_pow.ScalarList(Tensor[] self, Scalar[] exponent) -> Tensor[]` | Foreach 家族 |
| 11499 | `_foreach_pow_.List(Tensor(a!)[] self, Tensor[] exponent) -> ()` | Foreach 家族 |
| 11508 | `_foreach_pow_.Scalar(Tensor(a!)[] self, Scalar exponent) -> ()` | Foreach 家族 |
| 11517 | `_foreach_pow_.ScalarList(Tensor(a!)[] self, Scalar[] exponent) -> ()` | Foreach 家族 |
| 11458 | `_foreach_powsum.Scalar(Tensor[] self, Scalar ord=2, ScalarType? dtype=None) -> Tensor[]` | Foreach 家族 |
| 11526 | `_foreach_reciprocal(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11534 | `_foreach_reciprocal_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11543 | `_foreach_round(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11551 | `_foreach_round_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11560 | `_foreach_rsqrt(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11568 | `_foreach_rsqrt_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11577 | `_foreach_sigmoid(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11585 | `_foreach_sigmoid_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11594 | `_foreach_sign(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11602 | `_foreach_sign_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11611 | `_foreach_sin(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11619 | `_foreach_sin_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11628 | `_foreach_sinh(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11636 | `_foreach_sinh_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11645 | `_foreach_sqrt(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11653 | `_foreach_sqrt_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 10571 | `_foreach_sub.List(Tensor[] self, Tensor[] other, *, Scalar alpha=1) -> Tensor[]` | Foreach 家族 |
| 10554 | `_foreach_sub.Scalar(Tensor[] self, Scalar scalar) -> Tensor[]` | Foreach 家族 |
| 10588 | `_foreach_sub.ScalarList(Tensor[] self, Scalar[] scalars) -> Tensor[]` | Foreach 家族 |
| 10579 | `_foreach_sub_.List(Tensor(a!)[] self, Tensor[] other, *, Scalar alpha=1) -> ()` | Foreach 家族 |
| 10562 | `_foreach_sub_.Scalar(Tensor(a!)[] self, Scalar scalar) -> ()` | Foreach 家族 |
| 10596 | `_foreach_sub_.ScalarList(Tensor(a!)[] self, Scalar[] scalars) -> ()` | Foreach 家族 |
| 11663 | `_foreach_tan(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11671 | `_foreach_tan_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11680 | `_foreach_tanh(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11688 | `_foreach_tanh_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11697 | `_foreach_trunc(Tensor[] self) -> Tensor[]` | Foreach 家族 |
| 11705 | `_foreach_trunc_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 11714 | `_foreach_zero_(Tensor(a!)[] self) -> ()` | Foreach 家族 |
| 16280 | `_fused_adagrad_(Tensor(a!)[] self, Tensor(b!)[] grads, Tensor(c!)[] state_sums, Tensor(d!)[] state_steps, *, float lr, float lr_decay, float weight_decay, float eps, bool maximize, Tensor? grad_scale=None, Tensor? found_inf=None) -> ()` |  |
| 16288 | `_fused_adagrad_.tensor_lr(Tensor(a!)[] self, Tensor(b!)[] grads, Tensor(c!)[] state_sums, Tensor[] state_steps, *, Tensor lr, float lr_decay, float weight_decay, float eps, bool maximize, Tensor? grad_scale=None, Tensor? found_inf=None) -> ()` |  |
| 16214 | `_fused_adam_(Tensor(a!)[] self, Tensor(b!)[] grads, Tensor(c!)[] exp_avgs, Tensor(d!)[] exp_avg_sqs, Tensor(e!)[] max_exp_avg_sqs, Tensor[] state_steps, *, float lr, float beta1, float beta2, float weight_decay, float eps, bool amsgrad, bool maximize, Tensor? grad_scale=None, Tensor? found_inf=None) -> ()` | 同重载 |
| 16224 | `_fused_adam_.tensor_lr(Tensor(a!)[] self, Tensor(b!)[] grads, Tensor(c!)[] exp_avgs, Tensor(d!)[] exp_avg_sqs, Tensor(e!)[] max_exp_avg_sqs, Tensor[] state_steps, *, Tensor lr, float beta1, float beta2, float weight_decay, float eps, bool amsgrad, bool maximize, Tensor? grad_scale=None, Tensor? found_inf=None) -> ()` |  |
| 16236 | `_fused_adamw_(Tensor(a!)[] self, Tensor(b!)[] grads, Tensor(c!)[] exp_avgs, Tensor(d!)[] exp_avg_sqs, Tensor(e!)[] max_exp_avg_sqs, Tensor[] state_steps, *, float lr, float beta1, float beta2, float weight_decay, float eps, bool amsgrad, bool maximize, Tensor? grad_scale=None, Tensor? found_inf=None) -> ()` | 同重载 |
| 16246 | `_fused_adamw_.tensor_lr(Tensor(a!)[] self, Tensor(b!)[] grads, Tensor(c!)[] exp_avgs, Tensor(d!)[] exp_avg_sqs, Tensor(e!)[] max_exp_avg_sqs, Tensor[] state_steps, *, Tensor lr, float beta1, float beta2, float weight_decay, float eps, bool amsgrad, bool maximize, Tensor? grad_scale=None, Tensor? found_inf=None) -> ()` |  |
| 3311 | `_fused_rms_norm_backward(Tensor grad_out, Tensor input, int[] normalized_shape, Tensor rstd, Tensor? weight, bool[2] output_mask) -> (Tensor, Tensor)` |  |
| 16258 | `_fused_sgd_(Tensor(a!)[] self, Tensor(b!)[] grads, Tensor(c!)[] momentum_buffer_list, *, float weight_decay, float momentum, float lr, float dampening, bool nesterov, bool maximize, bool is_first_step, Tensor? grad_scale=None, Tensor? found_inf=None) -> ()` | 同重载 |
| 16268 | `_fused_sgd_.tensor_lr(Tensor(a!)[] self, Tensor(b!)[] grads, Tensor(c!)[] momentum_buffer_list, *, float weight_decay, float momentum, Tensor lr, float dampening, bool nesterov, bool maximize, bool is_first_step, Tensor? grad_scale=None, Tensor? found_inf=None) -> ()` |  |
| 15224 | `_jagged_to_padded_dense_forward(Tensor values, Tensor[] offsets, SymInt[] max_lengths, float padding_value=0.0) -> Tensor` |  |
| 7944 | `_local_scalar_dense(Tensor self) -> Scalar` |  |
| 6191 | `_nested_tensor_from_mask(Tensor t, Tensor mask, bool mask_check=True) -> Tensor` |  |
| 6196 | `_nested_tensor_from_mask_left_aligned(Tensor t, Tensor mask) -> bool` |  |
| 14943 | `_nested_tensor_from_tensor_list(Tensor[] list, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` |  |
| 6209 | `_nested_tensor_size(Tensor self) -> Tensor` |  |
| 15243 | `_nested_tensor_softmax_with_shape(Tensor self, Tensor query) -> Tensor` |  |
| 6221 | `_nested_tensor_storage_offsets(Tensor self) -> Tensor` |  |
| 6215 | `_nested_tensor_strides(Tensor self) -> Tensor` |  |
| 15231 | `_padded_dense_to_jagged_forward(Tensor dense, Tensor[] offsets, SymInt? total_L=None) -> Tensor` |  |
| 4540 | `_pdist_forward(Tensor self, float p=2) -> Tensor` |  |
| 15353 | `_scaled_dot_product_cudnn_attention(Tensor query, Tensor key, Tensor value, Tensor? attn_bias, bool compute_log_sumexp, float dropout_p=0.0, bool is_causal=False, bool return_debug_mask=False, *, float? scale=None) -> (Tensor output, Tensor logsumexp, Tensor cum_seq_q, Tensor cum_seq_k, SymInt max_q, SymInt max_k, Tensor philox_seed, Tensor philox_offset, Tensor debug_attn_mask)` | 同重载 |
| 15346 | `_scaled_dot_product_efficient_attention_backward(Tensor grad_out_, Tensor query, Tensor key, Tensor value, Tensor attn_bias, Tensor out, Tensor logsumexp, Tensor philox_seed, Tensor philox_offset, float dropout_p, bool[4] grad_input_mask, bool is_causal=False, *, float? scale=None) -> (Tensor, Tensor, Tensor, Tensor)` | 同重载 |
| 15295 | `_scaled_dot_product_flash_attention(Tensor query, Tensor key, Tensor value, float dropout_p=0.0, bool is_causal=False, bool return_debug_mask=False, *, float? scale=None) -> (Tensor output, Tensor logsumexp, Tensor cum_seq_q, Tensor cum_seq_k, SymInt max_q, SymInt max_k, Tensor rng_state, Tensor unused, Tensor debug_attn_mask)` | 同重载 |
| 15302 | `_scaled_dot_product_flash_attention.quantized(Tensor query, Tensor key, Tensor value, Tensor? q_descale, Tensor? k_descale, Tensor? v_descale, float dropout_p=0.0, bool is_causal=False, bool return_debug_mask=False, *, float? scale=None) -> (Tensor output, Tensor logsumexp, Tensor cum_seq_q, Tensor cum_seq_k, SymInt max_q, SymInt max_k, Tensor rng_state, Tensor unused, Tensor debug_attn_mask)` | 同重载 |
| 15312 | `_scaled_dot_product_fused_attention_overrideable(Tensor query, Tensor key, Tensor value, Tensor? attn_bias=None, float dropout_p=0.0, bool is_causal=False, bool return_debug_mask=False, *, float? scale=None) -> (Tensor output, Tensor logsumexp, Tensor cum_seq_q, Tensor cum_seq_k, SymInt max_q, SymInt max_k, Tensor philox_seed, Tensor philox_offset, Tensor debug_attn_mask)` |  |
| 15332 | `_scaled_dot_product_fused_attention_overrideable_backward(Tensor grad_out, Tensor query, Tensor key, Tensor value, Tensor attn_bias, bool[4] grad_input_mask, Tensor out, Tensor logsumexp, Tensor cum_seq_q, Tensor cum_seq_k, SymInt max_q, SymInt max_k, float dropout_p, bool is_causal, Tensor philox_seed, Tensor philox_offset, *, float? scale=None) -> (Tensor grad_query, Tensor grad_key, Tensor grad_value, Tensor grad_attn_bias)` |  |
| 13458 | `_slow_conv2d_backward.output_mask(Tensor grad_output, Tensor self, Tensor weight, SymInt[2] kernel_size, SymInt[2] stride, SymInt[2] padding, bool[3] output_mask) -> (Tensor grad_input, Tensor grad_weight, Tensor grad_bias)` |  |
| 13446 | `_slow_conv2d_forward(Tensor self, Tensor weight, SymInt[2] kernel_size, Tensor? bias, SymInt[2] stride, SymInt[2] padding) -> Tensor` |  |
| 13440 | `_slow_conv2d_forward.output(Tensor self, Tensor weight, SymInt[2] kernel_size, Tensor? bias, SymInt[2] stride, SymInt[2] padding, *, Tensor(a!) output) -> Tensor(a!)` |  |
| 7057 | `_sparse_mm_reduce_impl_backward(Tensor self, Tensor grad_out, Tensor weight, str reduce, Tensor arg_out, bool[2] output_mask) -> (Tensor, Tensor)` |  |
| 3409 | `_sparse_semi_structured_addmm(Tensor input, Tensor mat1, Tensor mat1_meta, Tensor mat2, *, Scalar alpha=1, Scalar beta=1, ScalarType? out_dtype=None) -> Tensor` |  |
| 7998 | `_thnn_differentiable_gru_cell_backward(Tensor grad_hy, Tensor input_gates, Tensor hidden_gates, Tensor hx, Tensor? input_bias, Tensor? hidden_bias) -> (Tensor, Tensor, Tensor, Tensor, Tensor)` |  |
| 7984 | `_thnn_differentiable_lstm_cell_backward(Tensor? grad_hy, Tensor? grad_cy, Tensor input_gates, Tensor hidden_gates, Tensor? input_bias, Tensor? hidden_bias, Tensor cx, Tensor cy) -> (Tensor, Tensor, Tensor, Tensor, Tensor)` |  |
| 7986 | `_thnn_fused_gru_cell(Tensor input_gates, Tensor hidden_gates, Tensor hx, Tensor? input_bias=None, Tensor? hidden_bias=None) -> (Tensor, Tensor)` |  |
| 7992 | `_thnn_fused_gru_cell_backward(Tensor grad_hy, Tensor workspace, bool has_bias) -> (Tensor, Tensor, Tensor, Tensor, Tensor)` |  |
| 7967 | `_thnn_fused_lstm_cell(Tensor input_gates, Tensor hidden_gates, Tensor cx, Tensor? input_bias=None, Tensor? hidden_bias=None) -> (Tensor, Tensor, Tensor)` |  |
| 7982 | `_thnn_fused_lstm_cell_backward(Tensor? grad_hy, Tensor? grad_cy, Tensor cx, Tensor cy, Tensor workspace, bool has_bias) -> (Tensor, Tensor, Tensor, Tensor, Tensor)` |  |
| 7976 | `_thnn_fused_lstm_cell_backward_impl(Tensor? grad_hy, Tensor? grad_cy, Tensor cx, Tensor cy, Tensor workspace, bool has_bias) -> (Tensor, Tensor, Tensor)` |  |
| 7366 | `_validate_sparse_coo_tensor_args(Tensor indices, Tensor values, int[] size, bool? is_coalesced=None, bool? check_pinning=None) -> ()` |  |
| 788 | `arange.out(Scalar end, *, Tensor(a!) out) -> Tensor(a!)` |  |
| 792 | `arange.start_out(Scalar start, Scalar end, Scalar step=1, *, Tensor(a!) out) -> Tensor(a!)` |  |
| 6717 | `batch_norm_backward(Tensor grad_out, Tensor input, Tensor weight, Tensor? running_mean, Tensor? running_var, Tensor? save_mean, Tensor? save_var, bool update, float eps, bool[3] output_mask, Tensor reserve) -> (Tensor, Tensor, Tensor)` |  |
| 1104 | `bernoulli.out(Tensor self, *, Generator? generator=None, Tensor(a!) out) -> Tensor(a!)` |  |
| 6889 | `clone(Tensor self, *, MemoryFormat? memory_format=None) -> Tensor` |  |
| 1684 | `convolution_backward(Tensor grad_output, Tensor input, Tensor weight, SymInt[]? bias_sizes, SymInt[] stride, SymInt[] padding, SymInt[] dilation, bool transposed, SymInt[] output_padding, SymInt groups, bool[3] output_mask) -> (Tensor, Tensor, Tensor)` |  |
| 1695 | `convolution_backward_overrideable(Tensor grad_output, Tensor input, Tensor weight, SymInt[] stride, SymInt[] padding, SymInt[] dilation, bool transposed, SymInt[] output_padding, SymInt groups, bool[3] output_mask) -> (Tensor grad_input, Tensor grad_weight, Tensor grad_bias)` |  |
| 1760 | `copy(Tensor self, Tensor src, bool non_blocking=False) -> Tensor` |  |
| 3433 | `fbgemm_linear_fp16_weight(Tensor input, Tensor packed_weight, Tensor bias) -> Tensor` |  |
| 3435 | `fbgemm_linear_fp16_weight.out(Tensor input, Tensor packed_weight, Tensor bias, Tensor(a!) output) -> Tensor` |  |
| 3429 | `fbgemm_linear_fp16_weight_fp32_activation(Tensor input, Tensor packed_weight, Tensor? bias) -> Tensor` |  |
| 3431 | `fbgemm_linear_fp16_weight_fp32_activation.out(Tensor input, Tensor packed_weight, Tensor? bias, Tensor(a!) output) -> Tensor` |  |
| 3419 | `fbgemm_linear_int8_weight(Tensor input, Tensor weight, Tensor packed, Tensor col_offsets, Scalar weight_scale, Scalar weight_zero_point, Tensor bias) -> Tensor` |  |
| 3417 | `fbgemm_linear_int8_weight_fp32_activation(Tensor input, Tensor weight, Tensor packed, Tensor col_offsets, Scalar weight_scale, Scalar weight_zero_point, Tensor bias) -> Tensor` |  |
| 3421 | `fbgemm_linear_quantize_weight(Tensor input) -> (Tensor, Tensor, float, int)` |  |
| 3423 | `fbgemm_pack_gemm_matrix_fp16(Tensor input) -> Tensor` |  |
| 3437 | `fbgemm_pack_quantized_matrix(Tensor input) -> Tensor` |  |
| 3439 | `fbgemm_pack_quantized_matrix.KN(Tensor input, int K, int N) -> Tensor` |  |
| 2087 | `gradient.array(Tensor self, *, int[] dim, int edge_order=1) -> Tensor[]` |  |
| 2084 | `gradient.scalararray(Tensor self, *, Scalar spacing, int[] dim, int edge_order=1) -> Tensor[]` |  |
| 2081 | `gradient.scalarint(Tensor self, *, Scalar? spacing=None, int? dim=None, int edge_order=1) -> Tensor[]` |  |
| 2093 | `gradient.scalarrayarray(Tensor self, *, Scalar[] spacing, int[] dim, int edge_order=1) -> Tensor[]` |  |
| 2090 | `gradient.scalarrayint(Tensor self, *, Scalar[] spacing, int? dim=None, int edge_order=1) -> Tensor[]` |  |
| 2099 | `gradient.tensorarray(Tensor self, *, Tensor[] spacing, int[] dim, int edge_order=1) -> Tensor[]` |  |
| 2096 | `gradient.tensorarrayint(Tensor self, *, Tensor[] spacing, int? dim=None, int edge_order=1) -> Tensor[]` |  |
| 2851 | `grid_sampler_2d_backward(Tensor grad_output, Tensor input, Tensor grid, int interpolation_mode, int padding_mode, bool align_corners, bool[2] output_mask) -> (Tensor, Tensor)` |  |
| 2880 | `grid_sampler_3d_backward(Tensor grad_output, Tensor input, Tensor grid, int interpolation_mode, int padding_mode, bool align_corners, bool[2] output_mask) -> (Tensor, Tensor)` |  |
| 9876 | `histogramdd(Tensor self, int[] bins, float[]? range=None, Tensor? weight=None, bool density=False) -> (Tensor hist, Tensor[] bin_edges)` |  |
| 9880 | `histogramdd.TensorList_bins(Tensor self, Tensor[] bins, float[]? range=None, Tensor? weight=None, bool density=False) -> (Tensor hist, Tensor[] bin_edges)` |  |
| 9878 | `histogramdd.int_bins(Tensor self, int bins, float[]? range=None, Tensor? weight=None, bool density=False) -> (Tensor hist, Tensor[] bin_edges)` |  |
| 3250 | `is_contiguous.memory_format(Tensor self, MemoryFormat memory_format) -> bool` |  |
| 7922 | `item(Tensor self) -> Scalar` |  |
| 14617 | `linalg__powsum(Tensor self, Scalar ord=2, int[1]? dim=None, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor` |  |
| 14625 | `linalg_matrix_norm(Tensor self, Scalar ord, int[] dim=[-2,-1], bool keepdim=False, *, ScalarType? dtype=None) -> Tensor` |  |
| 14628 | `linalg_matrix_norm.out(Tensor self, Scalar ord, int[] dim=[-2,-1], bool keepdim=False, *, ScalarType? dtype=None, Tensor(a!) out) -> Tensor(a!)` |  |
| 14631 | `linalg_matrix_norm.str_ord(Tensor self, str ord='fro', int[] dim=[-2,-1], bool keepdim=False, *, ScalarType? dtype=None) -> Tensor` |  |
| 14634 | `linalg_matrix_norm.str_ord_out(Tensor self, str ord='fro', int[] dim=[-2,-1], bool keepdim=False, *, ScalarType? dtype=None, Tensor(a!) out) -> Tensor(a!)` |  |
| 14599 | `linalg_vector_norm(Tensor self, Scalar ord=2, int[1]? dim=None, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor` |  |
| 14607 | `linalg_vector_norm.out(Tensor self, Scalar ord=2, int[1]? dim=None, bool keepdim=False, *, ScalarType? dtype=None, Tensor(a!) out) -> Tensor(a!)` |  |
| 3343 | `linear_backward(Tensor self, Tensor grad_output, Tensor weight, bool[3] output_mask) -> (Tensor, Tensor, Tensor)` |  |
| 12276 | `log_sigmoid_forward(Tensor self) -> (Tensor output, Tensor buffer)` |  |
| 12267 | `log_sigmoid_forward.output(Tensor self, *, Tensor(a!) output, Tensor(b!) buffer) -> (Tensor(a!), Tensor(b!))` |  |
| 7961 | `lstm_mps_backward(Tensor? grad_y, Tensor? grad_hy, Tensor? grad_cy, Tensor z_state, Tensor cell_state_fwd, Tensor input, Tensor layersOutputs, Tensor[] hx, Tensor[] params, bool has_biases, int num_layers, float dropout, bool train, bool bidirectional, bool batch_first) -> (Tensor, Tensor[], Tensor[])` |  |
| 3788 | `matmul_backward(Tensor grad, Tensor self, Tensor other, bool[2] mask) -> (Tensor, Tensor)` |  |
| 4113 | `miopen_rnn_backward(Tensor input, Tensor[] weight, int weight_stride0, Tensor weight_buf, Tensor hx, Tensor? cx, Tensor output, Tensor? grad_output, Tensor? grad_hy, Tensor? grad_cy, int mode, int hidden_size, int num_layers, bool batch_first, float dropout, bool train, bool bidirectional, int[] batch_sizes, Tensor? dropout_state, Tensor reserve, bool[4] output_mask) -> (Tensor, Tensor, Tensor, Tensor[])` |  |
| 3370 | `mkldnn_linear_backward(Tensor self, Tensor grad_output, Tensor weight, bool[3] output_mask) -> (Tensor, Tensor, Tensor)` |  |
| 4053 | `mps_convolution_backward(Tensor self, Tensor grad_output, Tensor weight, SymInt[] padding, SymInt[] stride, SymInt[] dilation, SymInt groups, bool[3] output_mask) -> (Tensor, Tensor, Tensor)` |  |
| 1901 | `mps_convolution_transpose_backward(Tensor self, Tensor grad_output, Tensor weight, SymInt[] padding, SymInt[] output_padding, SymInt[] stride, SymInt[] dilation, SymInt groups, bool[2] output_mask) -> (Tensor, Tensor)` |  |
| 11860 | `multi_margin_loss(Tensor self, Tensor target, Scalar p=1, Scalar margin=1, Tensor? weight=None, int reduction=Mean) -> Tensor` |  |
| 11853 | `multi_margin_loss.out(Tensor self, Tensor target, Scalar p=1, Scalar margin=1, Tensor? weight=None, int reduction=Mean, *, Tensor(a!) out) -> Tensor(a!)` |  |
| 11894 | `multilabel_margin_loss_forward(Tensor self, Tensor target, int reduction) -> (Tensor output, Tensor is_target)` |  |
| 11887 | `multilabel_margin_loss_forward.output(Tensor self, Tensor target, int reduction, *, Tensor(a!) output, Tensor(b!) is_target) -> (Tensor(a!), Tensor(b!))` |  |
| 4462 | `native_batch_norm_backward(Tensor grad_out, Tensor input, Tensor? weight, Tensor? running_mean, Tensor? running_var, Tensor? save_mean, Tensor? save_invstd, bool train, float eps, bool[3] output_mask) -> (Tensor, Tensor, Tensor)` |  |
| 2944 | `native_group_norm_backward(Tensor grad_out, Tensor input, Tensor mean, Tensor rstd, Tensor? weight, SymInt N, SymInt C, SymInt HxW, int group, bool[3] output_mask) -> (Tensor, Tensor, Tensor)` |  |
| 3290 | `native_layer_norm_backward(Tensor grad_out, Tensor input, SymInt[] normalized_shape, Tensor mean, Tensor rstd, Tensor? weight, Tensor? bias, bool[3] output_mask) -> (Tensor, Tensor, Tensor)` |  |
| 11970 | `nll_loss2d_forward(Tensor self, Tensor target, Tensor? weight, int reduction, SymInt ignore_index) -> (Tensor output, Tensor total_weight)` |  |
| 11962 | `nll_loss2d_forward.output(Tensor self, Tensor target, Tensor? weight, int reduction, SymInt ignore_index, *, Tensor(a!) output, Tensor(b!) total_weight) -> (Tensor(a!), Tensor(b!))` |  |
| 11937 | `nll_loss_forward(Tensor self, Tensor target, Tensor? weight, int reduction, SymInt ignore_index) -> (Tensor output, Tensor total_weight)` |  |
| 11928 | `nll_loss_forward.output(Tensor self, Tensor target, Tensor? weight, int reduction, SymInt ignore_index, *, Tensor(a!) output, Tensor(b!) total_weight) -> (Tensor(a!), Tensor(b!))` |  |
| 10428 | `normal.Tensor_Tensor(Tensor mean, Tensor std, *, Generator? generator=None) -> Tensor` |  |
| 10422 | `normal.Tensor_Tensor_out(Tensor mean, Tensor std, *, Generator? generator=None, Tensor(a!) out) -> Tensor(a!)` |  |
| 10404 | `normal.Tensor_float(Tensor mean, float std=1, *, Generator? generator=None) -> Tensor` |  |
| 10398 | `normal.Tensor_float_out(Tensor mean, float std=1, *, Generator? generator=None, Tensor(a!) out) -> Tensor(a!)` |  |
| 10416 | `normal.float_Tensor(float mean, Tensor std, *, Generator? generator=None) -> Tensor` |  |
| 10410 | `normal.float_Tensor_out(float mean, Tensor std, *, Generator? generator=None, Tensor(a!) out) -> Tensor(a!)` |  |
| 10434 | `normal.float_float(float mean, float std, SymInt[] size, *, Generator? generator=None, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` |  |
| 10439 | `normal.float_float_out(float mean, float std, SymInt[] size, *, Generator? generator=None, Tensor(a!) out) -> Tensor(a!)` |  |
| 3220 | `numel(Tensor self) -> int` |  |
| 7940 | `promote_types(ScalarType type1, ScalarType type2) -> ScalarType` |  |
| 7786 | `qscheme(Tensor self) -> QScheme` |  |
| 4711 | `rand.generator(SymInt[] size, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` | 等效采样 |
| 4721 | `rand.generator_out(SymInt[] size, *, Generator? generator, Tensor(a!) out) -> Tensor(a!)` | 同重载 |
| 4732 | `rand_like.generator(Tensor self, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor` | 同重载 |
| 4743 | `randint.generator(SymInt high, SymInt[] size, *, Generator? generator, ScalarType? dtype=long, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` |  |
| 4763 | `randint.generator_out(SymInt high, SymInt[] size, *, Generator? generator, Tensor(a!) out) -> Tensor(a!)` | 同重载 |
| 4753 | `randint.low_generator(SymInt low, SymInt high, SymInt[] size, *, Generator? generator, ScalarType? dtype=long, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` | 等效采样 |
| 4773 | `randint.low_generator_out(SymInt low, SymInt high, SymInt[] size, *, Generator? generator, Tensor(a!) out) -> Tensor(a!)` | 同重载 |
| 4802 | `randint_like.Tensor_generator(Tensor self, Tensor high, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor` |  |
| 4786 | `randint_like.generator(Tensor self, SymInt high, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor` |  |
| 4818 | `randint_like.low_generator_dtype(Tensor self, SymInt low, SymInt high, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor` |  |
| 4831 | `randn.generator(SymInt[] size, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` | 等效采样 |
| 4839 | `randn.generator_out(SymInt[] size, *, Generator? generator, Tensor(a!) out) -> Tensor(a!)` | 同重载 |
| 4850 | `randn_like.generator(Tensor self, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor` | 同重载 |
| 4863 | `randperm.generator(SymInt n, *, Generator? generator, ScalarType? dtype=long, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` | 同重载 |
| 4873 | `randperm.generator_out(SymInt n, *, Generator? generator, Tensor(a!) out) -> Tensor(a!)` | 同重载 |
| 13567 | `record_stream(Tensor(a!) self, Stream s) -> ()` | 同重载 |
| 7929 | `result_type.Scalar(Tensor tensor, Scalar other) -> ScalarType` |  |
| 7935 | `result_type.Scalar_Scalar(Scalar scalar1, Scalar scalar2) -> ScalarType` |  |
| 7932 | `result_type.Scalar_Tensor(Scalar scalar, Tensor tensor) -> ScalarType` |  |
| 7926 | `result_type.Tensor(Tensor tensor, Tensor other) -> ScalarType` |  |
| 88 | `retain_grad(Tensor(a!) self) -> ()` |  |
| 8071 | `set_.source_Storage(Tensor(a!) self, Storage source) -> Tensor(a!)` |  |
| 8080 | `set_.source_Storage_storage_offset(Tensor(a!) self, Storage source, SymInt storage_offset, SymInt[] size, SymInt[] stride=[]) -> Tensor(a!)` |  |
| 5483 | `size.int(Tensor self, int dim) -> int` |  |
| 13492 | `slow_conv3d_forward(Tensor self, Tensor weight, SymInt[3] kernel_size, Tensor? bias, SymInt[3] stride, SymInt[3] padding) -> Tensor` |  |
| 13487 | `slow_conv3d_forward.output(Tensor self, Tensor weight, SymInt[3] kernel_size, Tensor? bias, SymInt[3] stride, SymInt[3] padding, *, Tensor(a!) output) -> Tensor(a!)` |  |
| 5798 | `stride.int(Tensor self, int dim) -> int` |  |
| 185 | `sym_constrain_range(Scalar size, *, int? min=None, int? max=None) -> ()` |  |
| 189 | `sym_constrain_range_for_size(Scalar size, *, int? min=None, int? max=None) -> ()` |  |
| 5496 | `sym_is_contiguous(Tensor self, MemoryFormat memory_format=contiguous_format) -> SymBool` |  |
| 5503 | `sym_numel(Tensor self) -> SymInt` |  |
| 5489 | `sym_size.int(Tensor self, int dim) -> SymInt` |  |
| 5510 | `sym_storage_offset(Tensor self) -> SymInt` |  |
| 5804 | `sym_stride.int(Tensor self, int dim) -> SymInt` |  |
| 13437 | `thnn_conv2d(Tensor self, Tensor weight, SymInt[2] kernel_size, Tensor? bias=None, SymInt[2] stride=1, SymInt[2] padding=0) -> Tensor` |  |
| 13434 | `thnn_conv2d.out(Tensor self, Tensor weight, SymInt[2] kernel_size, Tensor? bias=None, SymInt[2] stride=1, SymInt[2] padding=0, *, Tensor(a!) out) -> Tensor(a!)` |  |

### LibTorch 2.13 无对应头文件或 schema（17）

| YAML 行号 | ATen schema | TrainKit |
| ---: | --- | --- |
| 15409 | `_cudnn_attention_forward_no_dropout_inplace(Tensor(a!) out, Tensor query, Tensor key, Tensor value, Tensor cum_seq_q, Tensor? cum_seq_k, SymInt max_q, SymInt max_k, bool is_causal=False, *, float? scale=None, Tensor? seqused_k=None, Tensor? block_table=None) -> Tensor logsumexp` |  |
| 7206 | `_grouped_mm.out(Tensor self, Tensor mat2, Tensor? offs=None, Tensor? bias=None, ScalarType? out_dtype=None, *, Tensor(a!) out) -> Tensor(a!)` |  |
| 6611 | `_philox_key_fold_in.Tensor(Tensor key, Tensor data) -> Tensor` |  |
| 6638 | `_philox_randint_(Tensor(a!) self, Tensor key, int? low=None, int? high=None) -> Tensor(a!)` |  |
| 6631 | `_philox_uniform_.Tensor(Tensor(a!) self, Tensor key, Tensor low, Tensor high) -> Tensor(a!)` |  |
| 7136 | `_quantize_tensor(Tensor input, *, int[] dim, int scaling_type, ScalarType qdata_dtype, int scaling_algorithm, int swizzle_type, bool scaling_type_use_square_block_size=False) -> Tensor[]` |  |
| 7142 | `_quantize_tensor_dual(Tensor input, *, int[] dim, int scaling_type, ScalarType qdata_dtype, int scaling_algorithm, int swizzle_type, bool scaling_type_use_square_block_size=False) -> Tensor[]` |  |
| 7161 | `_scaled_addmm(Tensor self, Tensor mat1, Tensor mat2, Tensor[] scale_a, int[] recipe_a, int[] swizzle_a, Tensor[] scale_b, int[] recipe_b, int[] swizzle_b, int[] contraction_dim=[], *, Scalar beta=1, Scalar alpha=1, bool use_fast_accum=False) -> Tensor` |  |
| 7171 | `_scaled_addmm.out(Tensor self, Tensor mat1, Tensor mat2, Tensor[] scale_a, int[] recipe_a, int[] swizzle_a, Tensor[] scale_b, int[] recipe_b, int[] swizzle_b, int[] contraction_dim=[], *, Scalar beta=1, Scalar alpha=1, bool use_fast_accum=False, Tensor(a!) out) -> Tensor(a!)` |  |
| 7166 | `_scaled_addmm_(Tensor(a!) self, Tensor mat1, Tensor mat2, Tensor[] scale_a, int[] recipe_a, int[] swizzle_a, Tensor[] scale_b, int[] recipe_b, int[] swizzle_b, int[] contraction_dim=[], *, Scalar beta=1, Scalar alpha=1, bool use_fast_accum=False) -> Tensor(a!)` |  |
| 7189 | `_scaled_grouped_mm_v2.out(Tensor self, Tensor mat2, Tensor[] scale_a, int[] recipe_a, int[] swizzle_a, Tensor[] scale_b, int[] recipe_b, int[] swizzle_b, Tensor? offs=None, Tensor? bias=None, ScalarType? out_dtype=None, int[] contraction_dim=[], bool use_fast_accum=False, *, Tensor(a!) out) -> Tensor(a!)` |  |
| 13160 | `_upsample_inter_area2d(Tensor self, SymInt[2] output_size, float? scales_h=None, float? scales_w=None) -> Tensor` |  |
| 13154 | `_upsample_inter_area2d.out(Tensor self, SymInt[2] output_size, float? scales_h=None, float? scales_w=None, *, Tensor(a!) out) -> Tensor(a!)` |  |
| 12972 | `_upsample_inter_area2d.vec(Tensor input, SymInt[]? output_size, float[]? scale_factors) -> Tensor` |  |
| 14458 | `linalg_matrix_sqrth(Tensor self) -> Tensor` |  |
| 14774 | `linalg_polar(Tensor A) -> (Tensor U, Tensor H)` |  |
| 14779 | `linalg_polar.out(Tensor A, *, Tensor(a!) U, Tensor(b!) H) -> (Tensor(a!) U, Tensor(b!) H)` |  |
