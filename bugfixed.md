# RDMA + humming quantization fix

## 结论

本次修改不再禁用 `--quantization humming` 的 RDMA 路径。

真正的问题是：source 端注册的是 vLLM/humming 在线量化后的最终 tensor layout，而 target 端在 RDMA 前用 dummy/native prepare 得到的 tensor 仍可能保持原始权重大小。用 target 当前大小直接和 source 注册大小比较，会把同一模型、同一启动参数下的合法 humming packed tensor 误判为 `ManifestMismatchError`。

修复后的路径是：

1. source manifest 同时记录注册时的最终 layout 和可选的原始 layout。
2. target 在 NIXL 注册前先拿到 source manifest。
3. 非 humming 保持原行为，不额外改 tensor。
4. humming target 用 `original_nbytes` 判断本地当前 tensor 是否对应同一个原始权重。
5. 原始大小匹配后，target 不替换模型里的 Parameter/Buffer 对象，而是创建 RDMA 专用的 `uint8` byte-view。
6. byte-view 指向原 tensor 的同一段 storage，大小按 source manifest 的最终 `size` 对齐。
7. target 用这组 transfer views 重新 register/publish tensors。
8. RDMA 前仍严格比较最终 manifest，只有最终 `size/shape/dtype/stride/storage/layout` 一致才接收。

也就是说，兼容判断可以看原始大小，实际 RDMA 注册对象必须按量化后的最终大小暴露；但模型 forward 看到的 tensor 对象和逻辑 shape 必须保持 vLLM/humming 自己创建的状态。

## 当前注册信息结构

`TensorDescriptor` 现在包含这些字段：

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

最终 layout 字段覆盖 RDMA 传输需要的事实信息；新增 original 字段用于处理 humming 这类“原始权重相同，但最终注册 buffer 改变”的情况。

如果某个量化实现没有暴露 original 字段，`original_*` 会保持空/0。此时不能只靠原始大小判断，但最终 manifest 比较仍会保护 RDMA 不写入错误大小的 buffer。

## 大小不一致分析

日志中的例子：

```text
Tensor 'vision_tower.encoder.blocks.0.mlp.fc0.bias' size mismatch:
source=1076 bytes, local=1536 bytes
```

这符合 humming 在线量化/packing 导致的现象：source 注册的是 post-load 后的 packed/quantized tensor，target 当前 tensor 仍是 prepare 后的原始或未完全 packed 布局。

修复前：

```text
source final size 1076  vs  target current size 1536  => reject
```

修复后：

```text
source original_nbytes 1536  vs  target current nbytes 1536  => 同一个原始权重
target 创建 1076 bytes 的 RDMA byte-view，alias 到本地 tensor storage
target register view 后 final size 1076  vs  source final size 1076  => 允许 RDMA
模型对象本身仍保持 humming/vLLM 创建的 shape 和 dtype
```

这兼容未启用 humming 的路径，因为非 humming 不会进入 manifest-driven transfer-view 逻辑。

## 二次修复：不能替换 humming 模型 tensor

新日志显示 RDMA 已经完成：

```text
Transfer complete: 1614 tensors, 76.44 GB
MxModelLoader.load_model() COMPLETE
```

随后在 vLLM profile_run 的 vision forward 中报：

```text
RuntimeError: check_tensor_common ... b.size(0) != expected_shape[0] => 432 != 72
```

这说明上一版“按 source manifest 替换 target Parameter/Buffer”的方向仍然不对：它让 RDMA 大小对齐了，但改变了 humming kernel 在 forward 时依赖的 tensor 逻辑 shape 或对象关系。

当前修复改为：

1. 不替换 `module._parameters` 或 `module._buffers`。
2. 对 humming manifest 中 size 不一致但 `original_nbytes` 匹配的 tensor，创建 `torch.uint8` transfer view。
3. transfer view 使用 `tensor.untyped_storage()`，data_ptr 指向原模型 tensor 的存储起点。
4. NIXL register/receive/publish 使用 transfer view。
5. 模型 forward 继续使用原来的 humming tensor 对象，避免 `b.size(0)` 这类 kernel shape 检查失败。

## 调试日志

新增按 tensor 名称过滤的 humming manifest prepare 日志。使用方式：

```bash
export MX_DEBUG_TENSOR_NAME=vision_tower.encoder.blocks.0.mlp.fc0.bias
```

命中后 target 会打印三类信息：

1. source manifest final layout：`size/dtype/shape/stride/storage_nbytes/layout_kind`。
2. source manifest original layout：`original_shape/original_dtype/original_nbytes`。
3. target 本地 tensor layout：`shape/dtype/numel/element_size/nbytes/stride/storage_offset/storage_nbytes/data_ptr`。

如果 local nbytes 等于 source final size，会打印 direct tensor 路径；如果不一致但 `original_nbytes` 匹配，会打印 byte-view 路径，包括 view 的 `shape/dtype/nbytes/data_ptr` 和保留下来的 local shape/dtype。

这个日志用于判断 mismatch 到底来自：

1. source 已经是量化/packed final buffer；
2. source 只是 checkpoint shard 后的原始 BF16 大小；
3. target dummy/post-process 产生了 padding/alignment 后的本地 layout；
4. target/source rank 或 shard 选择不一致。

## fallback 与清理策略

RDMA 失败现在区分两类：

1. manifest 不兼容，且 RDMA 写入尚未开始：reject 当前 source，尝试下一个 source，不做半初始化后的重建。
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
   - humming 下按 source manifest 构造 RDMA transfer views。
   - 先校验 `original_nbytes`，再按量化后的最终 descriptor 创建 alias 到原 storage 的 `uint8` view。
   - 不替换模型里的参数或 buffer，避免破坏 humming kernel 所需的逻辑 shape。
   - `MX_DEBUG_TENSOR_NAME` 命中时打印 source final/original layout、target local layout、以及 direct/view 注册决策。
   - 非 humming no-op。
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

已通过 Python smoke：

1. `check_transfer_allowed()` 对 `quantization="humming"` 返回 allowed。
2. humming manifest prepare 会创建 source manifest size 对齐的 `uint8` transfer view。
3. `original_nbytes` 不匹配会抛 `ManifestMismatchError`，用于 reject 当前 source。
4. transfer view 的 `data_ptr` 与原模型 tensor 一致，模型 Parameter/Buffer 对象和 shape 保持不变。
5. `MX_DEBUG_TENSOR_NAME` 命中时会打印 source/local/view 三组布局信息。
6. 非 humming `prepare_rdma_target_from_manifest()` 保持 no-op。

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

已通过格式化：

```text
/root/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin/rustfmt \
  modelexpress_server/src/p2p/backend.rs \
  modelexpress_server/src/p2p/backend/redis.rs \
  modelexpress_server/src/p2p/backend/kubernetes.rs \
  modelexpress_server/src/p2p/k8s_types.rs \
  modelexpress_server/src/p2p/state.rs
```

未完成：

1. `python -m pytest ...`：本机 Python 环境没有安装 `pytest`。
2. `uv run pytest ...`：环境没有 `pytest` 可执行文件。
3. `cargo test -p modelexpress-server p2p --lib`：测试依赖下载时 DNS 无法解析 `static.crates.io`，命令失败在依赖下载阶段。

这次已经完成了 server 编译级自测；不再存在之前 `TensorDescriptor` initializer 缺字段导致的 Rust 编译错误。

## 部署注意

这次 proto/manifest 结构有新增字段。新 client 可以读取旧 server 返回的 manifest，新增字段会是默认空/0；但旧 server 不会保存/返回 original layout，humming target 就缺少原始大小判断依据。

建议 server 和 client 一起替换。非 humming 场景对旧 manifest 仍兼容；humming RDMA 要获得完整修复，需要 source client、metadata server、target client 都使用本次版本。
