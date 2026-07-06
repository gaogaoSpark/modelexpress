# RDMA source-manifest driven target prepare

## 结论

当前问题已经不应再归因于 `--quantization humming` 本身。

以这个 tensor 为例：

```text
checkpoint:
  vision_tower.encoder.blocks.0.mlp.fc0.bias
  shape=[4304], dtype=BF16, nbytes=8608

source runtime manifest:
  shape=[538], dtype=torch.bfloat16, nbytes=1076

target old local:
  nbytes=1536
```

`1076 = 8608 / 8`，说明 source 端注册的是 checkpoint 权重按 8 路切分后的 BF16 shard，并不是 humming packed/quantized 后的 `uint8` buffer。真正的问题是 target 的 RDMA prepare 路径使用 dummy/post-process 生成了和 source native load 不一致的 tensor 结构，典型表现是 padding/alignment 后的本地大小。

因此新方案去掉 humming-only 特例，改为通用的 **source manifest 驱动 target 结构创建**：

1. target 在 NIXL 注册前先获取 source manifest。
2. 对 target 已存在的同名 parameter/buffer，如果本地大小已经等于 source final size，则保持不动。
3. 如果大小不一致，但 source descriptor 是普通 contiguous tensor，target 按 source `shape/dtype/size` 创建空 tensor。
4. 对 parameter 保留可用的 `requires_grad` 语义；非浮点/非复数 dtype 强制 `requires_grad=False`。
5. 对复杂 view/storage layout 不盲目重建，抛 `ManifestMismatchError`，让当前 source 被 reject。
6. target 重新 discover/register tensors。
7. RDMA receive 前仍严格比较最终 manifest，只有 `size/dtype/shape/stride/storage/layout` 一致才接收。

这个方案不读本地 checkpoint payload，不修改 vLLM 代码；source native load 的运行时 manifest 是 target prepare 的事实来源。

## 当前注册信息结构

`TensorDescriptor` 包含：

| 字段 | 含义 |
| --- | --- |
| `name` | tensor 名称 |
| `addr` | 注册到 NIXL 的 GPU 地址 |
| `size` | 当前注册 tensor 的字节数，也就是 RDMA 实际传输大小 |
| `device_id` | GPU device id |
| `dtype` | 当前注册 tensor dtype |
| `shape` | 当前注册 tensor shape |
| `stride` | 当前注册 tensor stride |
| `storage_offset` | view/storage tensor 的 storage offset |
| `storage_nbytes` | 底层 storage 的字节数 |
| `layout_kind` | `contiguous`、`view`、`storage_view` 等布局类型 |
| `original_shape` | 可选，量化/packing 前的原始 shape |
| `original_dtype` | 可选，量化/packing 前的原始 dtype |
| `original_nbytes` | 可选，量化/packing 前的原始字节数 |

final layout 字段用于 RDMA 注册和最终校验；original 字段仅作为额外兼容性提示，不再作为 humming-only 逻辑的前提。

## 调试日志

继续使用已有按 tensor 名称过滤的调试开关：

```bash
export MX_DEBUG_TENSOR_NAME=vision_tower.encoder.blocks.0.mlp.fc0.bias
```

命中后 target 会打印：

1. source final layout：`size/dtype/shape/stride/storage_nbytes/layout_kind`。
2. source original layout：`original_shape/original_dtype/original_nbytes`。
3. target local layout：`shape/dtype/numel/element_size/nbytes/stride/storage_offset/storage_nbytes/data_ptr`。
4. target prepare 决策：保持本地 tensor，还是按 source manifest 重建。

这个日志用于判断 mismatch 来自：

1. source 是 checkpoint shard 后的原始 BF16/FP16 tensor；
2. source 是量化/packed final buffer；
3. target dummy/post-process 产生了 padding/alignment；
4. target/source rank 或 shard 选择不一致。

## fallback 与清理策略

RDMA 失败区分两类：

1. manifest 不兼容，且 RDMA 写入尚未开始：reject 当前 source，尝试下一个 source。
2. RDMA receive 过程中失败，target 可能已有部分写入：shutdown NIXL、清空 `ctx.tensors/ctx.nixl_manager`，调用 adapter 释放失败模型，再让后续策略从干净状态重新加载。

vLLM adapter 的失败清理会：

1. 清空 `result.value/result.model` 引用。
2. `gc.collect()`。
3. CUDA 可用时执行 `torch.cuda.synchronize()`、`torch.cuda.empty_cache()`、`torch.cuda.ipc_collect()`。
4. 重新初始化前清理 vLLM compilation state，避免重复注册 layer 状态。

这避免 default load 在半初始化权重缓存上继续分配，从而放大成 CUDA OOM。

## 修改内容

Python client:

1. `modelexpress/types.py`
   - `TensorDescriptor` 增加 `original_shape/original_dtype/original_nbytes`。

2. `modelexpress/tensor_utils.py`
   - manifest layout 增加最终 `shape/stride/storage/layout`。
   - best-effort 采集 tensor 上的 `mx_original_*`、`original_*`、`logical_*` 等原始 layout 属性。

3. `modelexpress/metadata/publish.py`
   - 发布 manifest 时写入最终 layout 和原始 layout。
   - schema version 保持为 `2`。

4. `modelexpress/load_strategy/rdma_strategy.py`
   - P2P target 在本地 NIXL 注册前先 fetch source tensor manifest。
   - 调用 `adapter.prepare_rdma_target_from_manifest()` 后再 `register_tensors()`。
   - `ManifestMismatchError` 只 reject source；transfer 已开始后的异常才按 mutated failure 清理并 fallback。

5. `modelexpress/engines/vllm/adapter.py`
   - `prepare_rdma_target_from_manifest()` 改为通用 source-manifest structural prepare。
   - 不再判断 `quantization == "humming"`。
   - 对普通 contiguous parameter/buffer，按 source `shape/dtype/size` 创建目标空 tensor。
   - 对复杂 layout 保守 reject，避免写入错误结构。
   - `MX_DEBUG_TENSOR_NAME` 命中时打印 source final/original layout、target local layout、以及重建决策。
   - 失败重试前释放模型和 CUDA cache。

6. `modelexpress/p2p_pb2.py`
   - 重新生成并包含新增 proto 字段。
   - 对旧 protobuf runtime 兼容 optional `runtime_version` 校验。

Server/proto:

1. `modelexpress_common/proto/p2p.proto`
   - `TensorDescriptor` 增加 `original_shape/original_dtype/original_nbytes`。

2. `modelexpress_server/src/p2p/*`
   - Redis/Kubernetes/backend/state 的 tensor record 结构和序列化转换同步新增字段。
   - 兼容旧数据：K8s/Redis JSON 字段使用默认值，缺失时为空/0。

## 自测结果

已通过：

```text
python -m py_compile \
  modelexpress_client/python/modelexpress/adapter.py \
  modelexpress_client/python/modelexpress/engines/vllm/adapter.py \
  modelexpress_client/python/modelexpress/load_strategy/rdma_strategy.py \
  modelexpress_client/python/modelexpress/metadata/publish.py \
  modelexpress_client/python/modelexpress/nixl_transfer.py \
  modelexpress_client/python/modelexpress/tensor_utils.py \
  modelexpress_client/python/modelexpress/transfer_safety.py \
  modelexpress_client/python/modelexpress/types.py \
  modelexpress_client/python/modelexpress/p2p_pb2.py \
  modelexpress_client/python/tests/test_transfer_safety.py \
  modelexpress_client/python/tests/test_vllm_adapter.py
```

已通过 source-manifest structural prepare smoke：

1. local tensor 大小不一致时，按 source shape/dtype 重建 parameter。
2. source/local 大小一致时，保持原 tensor 不动。
3. `original_nbytes` 不匹配时抛 `ManifestMismatchError`。
4. 非 humming 同样走 source manifest structural prepare。
5. `MX_DEBUG_TENSOR_NAME` 命中时打印 source/local/rebuild 决策。

已通过 Rust 编译检查：

```text
RUSTC=/root/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin/rustc \
timeout 120s \
/root/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin/cargo check -p modelexpress-server
```

结果：

```text
Finished `dev` profile [unoptimized + debuginfo] target(s)
```

未完成：

1. `python -m pytest ...`：当前环境没有安装 `pytest`。
2. Go protobuf 生成：当前环境没有 `protoc-gen-go` / `protoc-gen-go-grpc`，`modelexpress_client/go/gen/modelexpress/p2p/p2p.pb.go` 仍需在具备 generator 的环境中从 `p2p.proto` 重新生成。

## 部署注意

这次 proto/manifest 结构有新增字段。新 client 可以读取旧 server 返回的 manifest，新增字段会是默认空/0；但如果 server 没升级，metadata 后端不会保存/返回 original layout。

建议 source client、target client、metadata server 一起替换，并让 source worker 重新 publish metadata。
