# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the vLLM engine adapter."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
import pytest

from modelexpress.types import TensorDescriptor
from modelexpress.types import ManifestMismatchError
from modelexpress.load_strategy.context import LoadResult
from modelexpress.engines.vllm.adapter import (
    RDMA_TRANSFER_TENSORS_KEY,
    VllmAdapter,
    _build_humming_transfer_tensors_from_manifest,
    _get_vllm_device_id,
    _get_vllm_worker_rank,
    build_vllm_load_context,
)
from modelexpress.metadata.publish import build_source_identity


def _vllm_config(*, rank: int, tp_size: int, pp_size: int):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            rank=rank,
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
        )
    )


def test_worker_rank_uses_torch_distributed_global_rank():
    config = _vllm_config(rank=2, tp_size=4, pp_size=2)
    device = torch.device("cuda", 0)

    with patch("torch.distributed.is_initialized", return_value=True), patch(
        "torch.distributed.get_rank", return_value=6,
    ):
        assert _get_vllm_worker_rank(config, device) == 6


def test_worker_rank_distinguishes_dp_replicas():
    config = _vllm_config(rank=0, tp_size=4, pp_size=2)
    device = torch.device("cuda", 0)

    with patch("torch.distributed.is_initialized", return_value=True), patch(
        "torch.distributed.get_rank", return_value=5,
    ):
        dp0_rank = _get_vllm_worker_rank(config, device)

    with patch("torch.distributed.is_initialized", return_value=True), patch(
        "torch.distributed.get_rank", return_value=13,
    ):
        dp1_rank = _get_vllm_worker_rank(config, device)

    assert dp0_rank == 5
    assert dp1_rank == 13


def test_worker_rank_falls_back_to_parallel_config_rank_pre_init():
    # Pre-init / bare-cuda path: torch.distributed not initialised AND device
    # has no index. Falls back to parallel_config.rank so workers in the same
    # DP still get distinct keys.
    config = _vllm_config(rank=3, tp_size=4, pp_size=2)
    bare_device = torch.device("cuda")

    with patch("torch.distributed.is_initialized", return_value=False):
        assert _get_vllm_worker_rank(config, bare_device) == 3


def test_vllm_device_id_uses_current_platform_device(monkeypatch):
    fake_platforms = SimpleNamespace(
        current_platform=SimpleNamespace(
            current_device=lambda: 2,
        ),
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)

    assert _get_vllm_device_id(torch.device("cuda")) == 2


def test_vllm_is_cuda_alike_uses_current_platform(monkeypatch):
    fake_platforms = SimpleNamespace(
        current_platform=SimpleNamespace(
            is_cuda_alike=lambda: True,
        ),
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())

    assert adapter.is_cuda_alike() is True


def test_prepare_rdma_target_preserves_extra_config_for_dummy_loader(monkeypatch):
    captured = {}

    class DummyModelLoader:
        def __init__(self, load_config):
            captured["load_config"] = load_config

        def load_weights(self, model, model_config):
            captured["model"] = model
            captured["model_config"] = model_config

    fake_dummy_loader = SimpleNamespace(DummyModelLoader=DummyModelLoader)
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.model_loader.dummy_loader",
        fake_dummy_loader,
    )

    vllm_config = _context_config(load_device="cpu")
    vllm_config.load_config.model_loader_extra_config = {"concurrency": 4}
    model_config = _model_config()
    adapter = VllmAdapter(vllm_config, model_config)
    model = MagicMock()

    result = adapter.prepare_rdma_target(LoadResult(value=model, model=model))

    assert result.model is model
    assert captured["model"] is model
    assert captured["model_config"] is model_config
    dummy_config = captured["load_config"]
    assert dummy_config.load_format == "dummy"
    assert dummy_config.model_loader_extra_config == {"concurrency": 4}
    assert vllm_config.load_config.model_loader_extra_config == {"concurrency": 4}


def test_prepare_rdma_target_preserves_quantization_extra_config(monkeypatch):
    captured = {}

    class DummyModelLoader:
        def __init__(self, load_config):
            captured["load_config"] = load_config

        def load_weights(self, model, model_config):
            pass

    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.model_loader.dummy_loader",
        SimpleNamespace(DummyModelLoader=DummyModelLoader),
    )

    extra_config = {
        "quantization": "humming",
        "humming": {"group_size": 128},
    }
    vllm_config = _context_config(load_device="cpu")
    vllm_config.load_config.model_loader_extra_config = extra_config

    adapter = VllmAdapter(vllm_config, _model_config())
    model = MagicMock()

    adapter.prepare_rdma_target(LoadResult(value=model, model=model))

    dummy_config = captured["load_config"]
    assert dummy_config.load_format == "dummy"
    assert dummy_config.model_loader_extra_config == extra_config


def test_build_source_identity_includes_quantization_extra_config():
    extra_config = {
        "quantization": "humming",
        "humming": {"group_size": 128},
    }
    vllm_config = _context_config(load_device="cpu")
    vllm_config.load_config.model_loader_extra_config = extra_config
    model_config = _model_config()
    model_config.quantization = "humming"

    identity = build_source_identity(vllm_config, model_config)

    assert identity.quantization == "humming"
    assert identity.extra_parameters["mx_manifest_schema_version"] == "2"
    assert identity.extra_parameters["mx_tensor_discovery_version"] == "2"
    assert (
        identity.extra_parameters["vllm_model_loader_extra_config"]
        == '{"humming":{"group_size":128},"quantization":"humming"}'
    )


def test_humming_manifest_prepare_builds_parameter_transfer_view():
    model = nn.Module()
    model.proj = nn.Linear(4, 4, bias=False)
    original_weight = model.proj.weight
    original_shape = tuple(model.proj.weight.shape)
    original_nbytes = model.proj.weight.numel() * model.proj.weight.element_size()
    desc = TensorDescriptor(
        name="proj.weight",
        addr=0,
        size=8,
        device_id=0,
        dtype="uint8",
        shape=[8],
        stride=[1],
        storage_offset=0,
        storage_nbytes=8,
        layout_kind="contiguous",
        original_shape=[4, 4],
        original_dtype="torch.float32",
        original_nbytes=original_nbytes,
    )

    transfer_tensors = _build_humming_transfer_tensors_from_manifest(
        model, [desc], torch.device("cpu"),
    )

    transfer_view = transfer_tensors["proj.weight"]
    assert transfer_view.dtype == torch.uint8
    assert transfer_view.numel() == 8
    assert transfer_view.data_ptr() == original_weight.data_ptr()
    assert model.proj.weight is original_weight
    assert tuple(model.proj.weight.shape) == original_shape


def test_humming_manifest_prepare_builds_buffer_transfer_view():
    model = nn.Module()
    model.block = nn.Module()
    model.block.register_buffer("packed", torch.empty(4, dtype=torch.float32))
    original_buffer = model.block.packed
    original_nbytes = model.block.packed.numel() * model.block.packed.element_size()
    desc = TensorDescriptor(
        name="block.packed",
        addr=0,
        size=4,
        device_id=0,
        dtype="uint8",
        shape=[4],
        stride=[1],
        storage_offset=0,
        storage_nbytes=4,
        layout_kind="contiguous",
        original_nbytes=original_nbytes,
    )

    transfer_tensors = _build_humming_transfer_tensors_from_manifest(
        model, [desc], torch.device("cpu"),
    )

    transfer_view = transfer_tensors["block.packed"]
    assert transfer_view.dtype == torch.uint8
    assert transfer_view.numel() == 4
    assert transfer_view.data_ptr() == original_buffer.data_ptr()
    assert model.block.packed is original_buffer


def test_humming_manifest_prepare_rejects_original_size_mismatch():
    model = nn.Module()
    model.proj = nn.Linear(4, 4, bias=False)
    desc = TensorDescriptor(
        name="proj.weight",
        addr=0,
        size=8,
        device_id=0,
        dtype="uint8",
        shape=[8],
        stride=[1],
        storage_offset=0,
        storage_nbytes=8,
        layout_kind="contiguous",
        original_nbytes=123,
    )

    with pytest.raises(ManifestMismatchError, match="original_nbytes"):
        _build_humming_transfer_tensors_from_manifest(model, [desc], torch.device("cpu"))


def test_prepare_rdma_target_from_manifest_humming_sets_transfer_views():
    vllm_config = _context_config(load_device="cpu")
    model_config = _model_config()
    model_config.quantization = "humming"
    adapter = VllmAdapter(vllm_config, model_config)
    model = nn.Module()
    model.proj = nn.Linear(4, 4, bias=False)
    original_weight = model.proj.weight
    desc = TensorDescriptor(
        name="proj.weight",
        addr=0,
        size=8,
        device_id=0,
        dtype="uint8",
        shape=[8],
        stride=[1],
        storage_offset=0,
        storage_nbytes=8,
        layout_kind="contiguous",
        original_nbytes=original_weight.numel() * original_weight.element_size(),
    )

    result = adapter.prepare_rdma_target_from_manifest(
        LoadResult(value=model, model=model), [desc],
    )

    transfer_tensors = result.metadata[RDMA_TRANSFER_TENSORS_KEY]
    assert adapter.discover_tensors(result) is transfer_tensors
    assert transfer_tensors["proj.weight"].numel() == 8
    assert transfer_tensors["proj.weight"].data_ptr() == original_weight.data_ptr()
    assert model.proj.weight is original_weight


def test_prepare_rdma_target_from_manifest_non_humming_is_noop():
    vllm_config = _context_config(load_device="cpu")
    model_config = _model_config()
    model_config.quantization = None
    adapter = VllmAdapter(vllm_config, model_config)
    model = nn.Module()
    model.proj = nn.Linear(4, 4, bias=False)
    original_weight = model.proj.weight
    desc = TensorDescriptor(
        name="proj.weight",
        addr=0,
        size=8,
        device_id=0,
        dtype="uint8",
        shape=[8],
        stride=[1],
        storage_offset=0,
        storage_nbytes=8,
        layout_kind="contiguous",
        original_nbytes=original_weight.numel() * original_weight.element_size(),
    )

    result = adapter.prepare_rdma_target_from_manifest(
        LoadResult(value=model, model=model), [desc],
    )

    assert result.model is model
    assert model.proj.weight is original_weight


def test_build_vllm_load_context_uses_current_platform_for_bare_cuda(monkeypatch):
    _stub_vllm_current_device(monkeypatch, current_device=2)
    _stub_metadata_client(monkeypatch)
    vllm_config = _context_config(load_device=None)

    ctx = build_vllm_load_context(vllm_config, _model_config())

    assert ctx.target_device == torch.device("cuda")
    assert ctx.target_device.index is None
    assert ctx.device_id == 2


def test_build_vllm_load_context_keeps_explicit_cuda_index(monkeypatch):
    _stub_vllm_current_device(monkeypatch, current_device=2)
    _stub_metadata_client(monkeypatch)
    vllm_config = _context_config(load_device="cuda:3")

    ctx = build_vllm_load_context(vllm_config, _model_config())

    assert ctx.target_device == torch.device("cuda:3")
    assert ctx.target_device.index == 3
    assert ctx.device_id == ctx.target_device.index


def _stub_vllm_current_device(monkeypatch, *, current_device: int) -> None:
    fake_platforms = SimpleNamespace(
        current_platform=SimpleNamespace(
            current_device=lambda: current_device,
        ),
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)


def _stub_metadata_client(monkeypatch) -> None:
    monkeypatch.setattr(
        "modelexpress.engines.vllm.adapter.create_metadata_client",
        lambda worker_rank: object(),
    )


def _context_config(*, load_device):
    return SimpleNamespace(
        device_config=SimpleNamespace(device="cuda"),
        load_config=SimpleNamespace(device=load_device),
        parallel_config=SimpleNamespace(
            rank=0,
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
        ),
    )


def _model_config():
    return SimpleNamespace(
        dtype=torch.bfloat16,
        model="test-model",
        quantization=None,
        revision=None,
    )
