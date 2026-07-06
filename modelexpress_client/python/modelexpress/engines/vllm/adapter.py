# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM implementation of the ModelExpress engine adapter contract."""

from __future__ import annotations

import copy
import gc
import logging
import os
import uuid
from typing import TYPE_CHECKING, Iterator

import torch

from ...adapter import EngineAdapter
from ...load_strategy.context import LoadContext, LoadResult
from ...metadata.client_factory import create_metadata_client
from ...metadata.publish import build_source_identity
from ...rank_utils import get_global_rank
from ...tensor_utils import (
    adopt_hidden_tensors,
    capture_tensor_attrs,
    collect_module_tensors,
    debug_tensor_enabled,
    tensor_debug_summary,
)
from ...types import ManifestMismatchError

logger = logging.getLogger("modelexpress.engines.vllm.adapter")

RDMA_TRANSFER_TENSORS_KEY = "rdma_transfer_tensors"

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class VllmAdapter(EngineAdapter):
    """Adapter that maps strategy hooks onto vLLM's native loader APIs."""

    def __init__(self, vllm_config, model_config):
        self.vllm_config = vllm_config
        self.model_config = model_config
        self.load_config = vllm_config.load_config
        self.target_device = self._resolve_target_device()

    def build_identity(self):
        return build_source_identity(self.vllm_config, self.model_config)

    def get_worker_rank(self) -> int:
        return _get_vllm_worker_rank(self.vllm_config, self.target_device)

    def get_global_rank(self) -> int:
        return get_global_rank(self.target_device)

    def get_device_id(self) -> int:
        return _get_vllm_device_id(self.target_device)

    def get_target_device(self) -> torch.device:
        return self.target_device

    def is_cuda_alike(self) -> bool:
        from vllm.platforms import current_platform

        return bool(current_platform.is_cuda_alike())

    def discover_tensors(self, result: LoadResult) -> dict[str, torch.Tensor]:
        transfer_tensors = result.metadata.get(RDMA_TRANSFER_TENSORS_KEY)
        if transfer_tensors is not None:
            return transfer_tensors
        if result.model is None:
            raise RuntimeError("vLLM tensor discovery requires result.model")
        adopt_hidden_tensors(result.model)
        return collect_module_tensors(result.model)

    def prepare_rdma_target(self, result: LoadResult) -> LoadResult:
        if result.model is None:
            raise RuntimeError("vLLM RDMA target preparation requires result.model")

        from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

        dummy_config = copy.copy(self.load_config)
        try:
            dummy_config.load_format = "dummy"
        except AttributeError:
            object.__setattr__(dummy_config, "load_format", "dummy")
        DummyModelLoader(dummy_config).load_weights(result.model, self.model_config)
        return result

    def before_rdma_receive(self, result: LoadResult) -> LoadResult:
        return self._process_weights_after_loading(result)

    def prepare_rdma_target_from_manifest(
        self,
        result: LoadResult,
        source_tensors,
    ) -> LoadResult:
        if result.model is None:
            raise RuntimeError("vLLM RDMA target manifest preparation requires result.model")
        if (self.model_config.quantization or "").lower() != "humming":
            return result

        transfer_tensors = _build_humming_transfer_tensors_from_manifest(
            result.model,
            source_tensors,
            self.target_device,
        )
        if transfer_tensors:
            result.metadata[RDMA_TRANSFER_TENSORS_KEY] = transfer_tensors
            logger.warning(
                "[Worker %s] Prepared %d humming RDMA transfer tensor views "
                "from source manifest without replacing model tensors",
                self.get_global_rank(),
                len(transfer_tensors),
            )
        return result

    def apply_weight_iter(
        self,
        result: LoadResult,
        weights_iter: Iterator[tuple[str, torch.Tensor]],
    ) -> LoadResult:
        if result.model is None:
            raise RuntimeError("vLLM weight iterator loading requires result.model")
        result.model.load_weights(weights_iter)
        return result

    def build_model_streamer_weight_iter(
        self,
        model_uri: str,
        model: torch.nn.Module | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        from vllm.model_executor.model_loader.runai_streamer_loader import (
            RunaiModelStreamerLoader,
        )

        load_config = copy.copy(self.load_config)
        extra_config = dict(getattr(load_config, "model_loader_extra_config", None) or {})
        if self._model_streamer_distributed_enabled():
            extra_config["distributed"] = True
        _set_load_config_extra_config(load_config, extra_config)

        loader = RunaiModelStreamerLoader(load_config)
        revision = getattr(self.model_config, "revision", None)
        return loader._get_weights_iterator(model_uri, revision)

    def load_via_native(self, result: LoadResult) -> LoadResult:
        if result.model is None:
            raise RuntimeError("vLLM native loading requires result.model")

        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

        disk_config = copy.copy(self.load_config)
        try:
            disk_config.load_format = "auto"
        except AttributeError:
            object.__setattr__(disk_config, "load_format", "auto")

        DefaultModelLoader(disk_config).load_weights(result.model, self.model_config)
        return result

    def after_weight_iter_load(self, result: LoadResult) -> LoadResult:
        return self._process_weights_after_loading(result)

    def after_native_load(self, result: LoadResult) -> LoadResult:
        return self._process_weights_after_loading(result)

    def reinit_for_retry(self, result: LoadResult) -> LoadResult:
        from vllm.model_executor.model_loader.utils import initialize_model

        self.release_failed_load(result)
        self._reset_compilation_state()
        logger.info(
            "[Worker %s] Re-initializing vLLM model after failed strategy",
            self.get_global_rank(),
        )
        with self.target_device:
            model = initialize_model(
                vllm_config=self.vllm_config,
                model_config=self.model_config,
            )
        return LoadResult(value=model, model=model, publishable=result.publishable)

    def release_failed_load(self, result: LoadResult) -> LoadResult:
        old_value = result.value
        old_model = result.model
        result.value = None
        result.model = None
        del old_value
        del old_model
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize(self.target_device)
            except Exception as e:
                logger.debug("CUDA synchronize during failed-load cleanup failed: %s", e)
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception as e:
                logger.debug("CUDA IPC cleanup during failed-load cleanup failed: %s", e)
        return LoadResult(value=None, model=None, publishable=result.publishable)

    def _process_weights_after_loading(self, result: LoadResult) -> LoadResult:
        if result.model is None:
            raise RuntimeError("vLLM post-load processing requires result.model")

        from vllm.model_executor.model_loader.utils import process_weights_after_loading

        with capture_tensor_attrs():
            process_weights_after_loading(
                result.model, self.model_config, self.target_device,
            )
        return result

    def _resolve_target_device(self) -> torch.device:
        load_device = (
            self.vllm_config.device_config.device
            if self.load_config.device is None
            else self.load_config.device
        )
        return torch.device(load_device)

    def _reset_compilation_state(self) -> None:
        compilation_config = self.vllm_config.compilation_config
        # vLLM registers attention / MLA / Mamba / FusedMoE layers into fields
        # on vllm_config.compilation_config during initialize_model(). Those
        # fields live on the config object, so they survive del model and trip
        # duplicate registration on the next initialize_model().
        compilation_config.static_forward_context.clear()
        compilation_config.static_all_moe_layers.clear()
        compilation_config.enabled_custom_ops.clear()
        compilation_config.disabled_custom_ops.clear()
        compilation_config.traced_files.clear()
        compilation_config.compilation_time = 0.0

    def _model_streamer_distributed_enabled(self) -> bool:
        tp_size = getattr(self.vllm_config.parallel_config, "tensor_parallel_size", 1)
        return (
            tp_size > 1
            and os.environ.get("MX_MS_DISTRIBUTED", "0").lower() in ("1", "true")
        )


def _build_humming_transfer_tensors_from_manifest(
    model: torch.nn.Module,
    source_tensors,
    target_device: torch.device,
) -> dict[str, torch.Tensor]:
    modules = dict(model.named_modules())
    transfer_tensors: dict[str, torch.Tensor] = {}

    for desc in source_tensors:
        if desc.name.endswith(".__storage"):
            continue
        module_name, _, leaf = desc.name.rpartition(".")
        module = modules.get(module_name) if module_name else model
        if module is None or not leaf:
            continue

        old_tensor = None
        is_parameter = leaf in module._parameters and module._parameters[leaf] is not None
        is_buffer = leaf in module._buffers and module._buffers[leaf] is not None
        if is_parameter:
            old_tensor = module._parameters[leaf].data
        elif is_buffer:
            old_tensor = module._buffers[leaf]
        else:
            continue

        old_nbytes = old_tensor.numel() * old_tensor.element_size()
        if debug_tensor_enabled(desc.name):
            logger.warning(
                "Humming RDMA manifest prepare: source=(name=%r size=%d "
                "dtype=%r shape=%s stride=%s storage_offset=%d "
                "storage_nbytes=%d layout_kind=%r original_shape=%s "
                "original_dtype=%r original_nbytes=%d) local=(%s)",
                desc.name,
                desc.size,
                desc.dtype,
                list(desc.shape or []),
                list(desc.stride or []),
                desc.storage_offset,
                desc.storage_nbytes,
                desc.layout_kind,
                list(desc.original_shape or []),
                desc.original_dtype,
                desc.original_nbytes,
                tensor_debug_summary(desc.name, old_tensor),
            )
        if old_nbytes == desc.size:
            transfer_tensors[desc.name] = old_tensor
            if debug_tensor_enabled(desc.name):
                logger.warning(
                    "Humming RDMA manifest prepare: using local tensor directly "
                    "for %r because local nbytes matches source size (%d)",
                    desc.name,
                    desc.size,
                )
            continue
        if desc.original_nbytes and old_nbytes != desc.original_nbytes:
            raise ManifestMismatchError(
                f"Cannot prepare humming RDMA tensor {desc.name!r}: "
                f"source original_nbytes={desc.original_nbytes}, "
                f"local current nbytes={old_nbytes}"
            )

        transfer_tensors[desc.name] = _byte_view_for_descriptor(old_tensor, desc)
        if debug_tensor_enabled(desc.name):
            view = transfer_tensors[desc.name]
            logger.warning(
                "Humming RDMA manifest prepare: using byte-view for %r "
                "view=(%s) local_shape_preserved=%s local_dtype_preserved=%s",
                desc.name,
                tensor_debug_summary(desc.name, view),
                list(old_tensor.shape),
                old_tensor.dtype,
            )

    return transfer_tensors


def _byte_view_for_descriptor(tensor: torch.Tensor, desc) -> torch.Tensor:
    storage = tensor.untyped_storage()
    try:
        storage_nbytes = int(storage.nbytes())
    except Exception:
        storage_nbytes = tensor.numel() * tensor.element_size()
    byte_offset = _tensor_storage_byte_offset(tensor)
    available = storage_nbytes - byte_offset
    if desc.size > available:
        raise ManifestMismatchError(
            f"Cannot prepare humming RDMA tensor {desc.name!r}: "
            f"source expects {desc.size} bytes but local storage has only "
            f"{available} bytes from tensor data_ptr"
        )
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage,
        byte_offset,
        (int(desc.size),),
        (1,),
    )


def _tensor_storage_byte_offset(tensor: torch.Tensor) -> int:
    try:
        return int(tensor.data_ptr() - tensor.untyped_storage().data_ptr())
    except Exception:
        return int(tensor.storage_offset() * tensor.element_size())


def _set_load_config_extra_config(load_config, extra_config: dict) -> None:
    try:
        load_config.model_loader_extra_config = extra_config
    except AttributeError:
        object.__setattr__(load_config, "model_loader_extra_config", extra_config)


def _get_vllm_worker_rank(
    vllm_config: VllmConfig, target_device: torch.device
) -> int:
    """Return the vLLM model-shard key (torch.distributed world rank).

    Falls back to vllm_config.parallel_config.rank when torch.distributed is
    not initialised and the target device has no index (pre-init / bare-cuda
    test paths), so workers in the same DP still get distinct keys.
    """
    worker_rank = get_global_rank(target_device)
    if worker_rank == 0 and target_device.index is None:
        worker_rank = int(vllm_config.parallel_config.rank)
    logger.debug("vLLM worker rank: %d", worker_rank)
    return worker_rank


def _get_vllm_device_id(target_device: torch.device) -> int:
    """Return the local CUDA ordinal vLLM assigned to this worker."""
    if target_device.index is not None:
        device_id = int(target_device.index)
        logger.debug("Got vLLM device id from target_device: %d", device_id)
        return device_id

    from vllm.platforms import current_platform

    device_id = int(current_platform.current_device())
    logger.debug("Got vLLM device id from current_platform: %d", device_id)
    return device_id


def build_vllm_load_context(vllm_config, model_config) -> LoadContext:
    """Build a LoadContext from vLLM config objects."""

    adapter = VllmAdapter(vllm_config, model_config)
    global_rank = adapter.get_global_rank()
    worker_rank = adapter.get_worker_rank()
    return LoadContext(
        model_config=model_config,
        load_config=vllm_config.load_config,
        target_device=adapter.get_target_device(),
        global_rank=global_rank,
        worker_rank=worker_rank,
        device_id=adapter.get_device_id(),
        identity=adapter.build_identity(),
        mx_client=create_metadata_client(worker_rank=worker_rank),
        worker_id=uuid.uuid4().hex[:8],
        adapter=adapter,
    )
