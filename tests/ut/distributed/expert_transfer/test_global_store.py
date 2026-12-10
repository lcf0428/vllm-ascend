# SPDX-License-Identifier: Apache-2.0
"""Canonical publication and exact native byte ranges, without NPU hardware."""

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.expert_transfer.expert_offload_manager import HostExpertStore
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import PreparedExpertTensor
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import TorchExpertTransfer
from vllm_ascend.distributed.expert_transfer.global_store.directory import CanonicalExpertDirectory
from vllm_ascend.distributed.expert_transfer.global_store.owner import ExpertOwnerLayout
from vllm_ascend.distributed.expert_transfer.global_store.provider import GlobalExpertSourceProvider
from vllm_ascend.distributed.expert_transfer.global_store.types import (
    ExpertByteSpan,
    ExpertLayerKey,
    NativeExpertLayout,
)

KEY = ExpertLayerKey("model-A", "backbone", "model.layers.0.mlp.experts")
NAMES = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def make_shard(rank=0, *, experts=12, ep_size=2):
    owner = ExpertOwnerLayout(experts, ep_size, rank)
    store = HostExpertStore(SimpleNamespace(local_num_experts=owner.num_owned_experts), NAMES, owner_layout=owner)
    for field, name in enumerate(NAMES):
        # Semantic rows use 24 bytes; physical storage includes 48 bytes per expert.
        layout = NativeExpertLayout((2, 3), (6, 1), "torch.float32", 29, 48)
        data = torch.empty(owner.num_owned_experts, 48, dtype=torch.uint8)
        for row, expert_id in enumerate(owner.expert_ids):
            data[row].fill_(expert_id * len(NAMES) + field)
        chunks = tuple(data.split(4))
        store.prepared[name] = PreparedExpertTensor(chunks[0], 48, chunks[1:], layout)
    return store


def make_directory(*stores):
    directory = CanonicalExpertDirectory(KEY, 12, 2, NAMES)
    for store in stores:
        directory.publish(KEY, store)
    return directory


@pytest.mark.parametrize("ep_size", [1, 2, 4])
def test_owner_global_id_round_trip_and_independent_residency(ep_size):
    owners = [ExpertOwnerLayout(16, ep_size, rank) for rank in range(ep_size)]
    assert [eid for owner in owners for eid in owner.expert_ids] == list(range(16))
    for owner in owners:
        for row, expert_id in enumerate(owner.expert_ids):
            assert owner.owner_of(expert_id) == owner.ep_rank
            assert owner.local_row(expert_id) == row
            assert owner.global_id(row) == expert_id
        with pytest.raises(FrozenInstanceError):
            owner.ep_rank = 0


@pytest.mark.parametrize(
    "options",
    [
        {"num_experts": 0}, {"num_experts": True}, {"num_experts": 7, "ep_size": 2},
        {"num_experts": 8, "ep_size": 0}, {"num_experts": 8, "ep_size": False},
        {"num_experts": 8, "ep_rank": -1}, {"num_experts": 8, "ep_size": 2, "ep_rank": 2},
        {"num_experts": 8, "ep_rank": True},
    ],
)
def test_invalid_owner_layout(options):
    with pytest.raises(ValueError):
        ExpertOwnerLayout(**options)


@pytest.mark.parametrize("expert_id", [-1, 12, True, 1.5])
def test_owner_rejects_invalid_global_ids(expert_id):
    with pytest.raises(ValueError, match="global expert ID"):
        ExpertOwnerLayout(12, 2, 1).local_row(expert_id)


def test_owner_local_row_is_not_a_global_id():
    owner = ExpertOwnerLayout(12, 2, 1)
    assert owner.local_row(6) == 0
    with pytest.raises(KeyError, match="not owned"):
        owner.local_row(0)
    with pytest.raises(ValueError, match="owner-local row"):
        owner.global_id(6)


def test_shifted_chunk_sources_cover_only_one_expert_and_short_tail():
    backing = torch.arange(120, dtype=torch.uint8)
    chunk = backing[8:104].reshape(2, 48)
    tail = torch.full((1, 48), 222, dtype=torch.uint8)
    prepared = PreparedExpertTensor(chunk, 48, (tail,))
    source = prepared.source_span(1)
    assert source.data_ptr == backing.data_ptr() + 56
    assert source.nbytes == 48
    assert source.allocation is chunk
    torch.testing.assert_close(source.byte_view, backing[56:104])
    assert prepared.num_experts == 3
    torch.testing.assert_close(prepared.source_span(2).byte_view, tail[0])


@pytest.mark.parametrize("row", [-1, 3, True, 0.5])
def test_prepared_source_rejects_out_of_bounds_rows(row):
    with pytest.raises(ValueError, match="prepared expert row"):
        PreparedExpertTensor(torch.zeros(3, 8, dtype=torch.uint8), 8).source_span(row)


@pytest.mark.parametrize(
    "data,offset,size",
    [
        (torch.zeros(8), 0, 4),
        (torch.zeros(4, 4, dtype=torch.uint8).t(), 0, 4),
        (torch.zeros(8, dtype=torch.uint8), -1, 4),
        (torch.zeros(8, dtype=torch.uint8), 4, 5),
        (torch.zeros(8, dtype=torch.uint8), 0, 0),
        (torch.zeros(8, dtype=torch.uint8), True, 4),
    ],
)
def test_byte_span_rejects_invalid_or_overwide_views(data, offset, size):
    with pytest.raises(ValueError):
        ExpertByteSpan(data, offset, size)


def test_prepared_chunks_reject_malformed_rows_and_layout():
    with pytest.raises(ValueError, match="uniform byte rows"):
        PreparedExpertTensor(torch.zeros(3, 8, dtype=torch.uint8), 8, (torch.zeros(4, 8, dtype=torch.uint8),))
    with pytest.raises(ValueError, match="uniform byte rows"):
        PreparedExpertTensor(torch.zeros(3, 7, dtype=torch.uint8), 8)
    with pytest.raises(ValueError, match="byte count"):
        PreparedExpertTensor(
            torch.zeros(3, 8, dtype=torch.uint8), 8, layout=NativeExpertLayout((2,), (1,), "torch.float32", None, 16)
        )


def test_directory_requires_all_owners_before_global_lookup():
    first, second = make_shard(0), make_shard(1)
    directory = make_directory(second)
    with pytest.raises(RuntimeError, match="sealed"):
        directory.bundle(7)
    with pytest.raises(RuntimeError, match="sealed"):
        GlobalExpertSourceProvider(directory)
    with pytest.raises(ValueError, match="missing owner"):
        directory.seal()
    directory.publish(KEY, first)
    directory.seal()
    provider = GlobalExpertSourceProvider(directory)
    for expert_id in range(12):
        bundle = directory.bundle(expert_id)
        assert bundle.owner == expert_id // 6
        assert bundle.expert_id == expert_id and bundle.layer == KEY
        assert tuple(field.name for field in bundle.fields) == NAMES
        assert provider.source(expert_id, NAMES[0]).byte_view.tolist() == [expert_id * 4] * 48
    with pytest.raises(RuntimeError, match="sealed"):
        directory.publish(KEY, first)
    with pytest.raises(TypeError):
        directory.layouts[NAMES[0]] = None


@pytest.mark.parametrize(
    "key",
    [
        replace(KEY, model_id="model-B"), replace(KEY, role="draft"),
        replace(KEY, layer_name="model.layers.1.mlp.experts"), replace(KEY, layout_version=2),
    ],
)
def test_directory_isolates_model_role_layer_and_layout_version(key):
    directory = make_directory()
    with pytest.raises(ValueError, match="mismatch"):
        directory.publish(key, make_shard())
    directory.publish(KEY, make_shard())


def test_directory_rejects_duplicate_or_different_owner_geometry():
    directory = make_directory(make_shard(0))
    with pytest.raises(ValueError, match="duplicate canonical"):
        directory.publish(KEY, make_shard(0))
    with pytest.raises(ValueError, match="different global"):
        directory.publish(KEY, make_shard(1, experts=16))


@pytest.mark.parametrize("change", ["missing", "extra", "metadata", "count"])
def test_directory_rejects_incomplete_native_bundles_atomically(change):
    store = make_shard()
    if change == "missing":
        del store.prepared[NAMES[-1]]
    elif change == "extra":
        store.prepared["unexpected_scale"] = store.prepared[NAMES[-1]]
    elif change == "metadata":
        store.prepared[NAMES[0]] = replace(store.prepared[NAMES[0]], layout=None)
    else:
        data = torch.empty(5, 48, dtype=torch.uint8)
        store.prepared[NAMES[0]] = replace(store.prepared[NAMES[0]], data=data, extra_data=())
    directory = make_directory()
    with pytest.raises(ValueError):
        directory.publish(KEY, store)
    # Rejected publication must not consume the owner rank.
    directory.publish(KEY, make_shard())


@pytest.mark.parametrize(
    "change",
    [{"shape": (3, 2)}, {"stride": (1, 2)}, {"dtype": "torch.int32"}, {"storage_format": 2}],
)
def test_directory_requires_identical_native_layouts_across_owners(change):
    store = make_shard(1)
    item = store.prepared[NAMES[0]]
    store.prepared[NAMES[0]] = replace(item, layout=replace(item.layout, **change))
    directory = make_directory(make_shard(0))
    with pytest.raises(ValueError, match="incompatible native"):
        directory.publish(KEY, store)
    directory.publish(KEY, make_shard(1))
    directory.seal()


def test_directory_rejects_overlapping_fields_before_publication():
    store = make_shard()
    store.prepared[NAMES[1]] = store.prepared[NAMES[0]]
    directory = make_directory()
    with pytest.raises(ValueError, match="overlapping expert fields"):
        directory.publish(KEY, store)
    directory.publish(KEY, make_shard())


def test_provider_retains_sources_after_owner_python_objects_are_released():
    directory = make_directory(make_shard(0), make_shard(1))
    directory.seal()
    provider = GlobalExpertSourceProvider(directory)
    span = provider.source(11, NAMES[-1])
    pointer = span.data_ptr
    # No copy or recreation of a whole chunk/storage is required.
    del directory
    assert provider.source(11, NAMES[-1]).data_ptr == pointer
    assert span.byte_view.tolist() == [47] * 48


def test_cpu_transfer_loads_remote_native_padding_without_reconversion():
    directory = make_directory(make_shard(0), make_shard(1))
    directory.seal()
    provider = GlobalExpertSourceProvider(directory)
    backing = {name: torch.zeros(2, 2, 6, dtype=torch.float32) for name in NAMES}
    destinations = {name: tensor[..., :3] for name, tensor in backing.items()}
    TorchExpertTransfer.copy_experts(None, None, destinations, ((7, 0), (1, 1)), "cpu", source_provider=provider)
    for field, name in enumerate(NAMES):
        actual = backing[name].view(torch.uint8).reshape(2, 48)
        assert actual[0].tolist() == [28 + field] * 48
        assert actual[1].tolist() == [4 + field] * 48


@pytest.mark.parametrize("loads", [((0, -1),), ((0, 2),), ((12, 0),), ((0, 0), (1, 0))])
def test_invalid_copy_plan_is_rejected_before_any_destination_write(loads):
    directory = make_directory(make_shard(0), make_shard(1))
    directory.seal()
    provider = GlobalExpertSourceProvider(directory)
    destinations = {name: torch.full((2, 2, 6), 17.0) for name in NAMES}
    with pytest.raises(ValueError):
        TorchExpertTransfer.copy_experts(None, None, destinations, loads, "cpu", source_provider=provider)
    for tensor in destinations.values():
        assert torch.all(tensor == 17)


def test_native_copy_rejects_invalid_storage_and_resident_source_slots():
    directory = make_directory(make_shard(0), make_shard(1))
    directory.seal()
    provider = GlobalExpertSourceProvider(directory)
    destinations = {name: torch.zeros(2, 2, 6) for name in NAMES}
    too_small = {name: torch.zeros(2, 1) for name in NAMES}
    with pytest.raises(ValueError, match="physical storage"):
        TorchExpertTransfer.copy_experts(None, None, too_small, ((0, 0),), "cpu", source_provider=provider)
    shifted = {name: torch.zeros(3, 2, 6)[1:] for name in NAMES}
    with pytest.raises(ValueError, match="zero-offset"):
        TorchExpertTransfer.copy_experts(None, None, shifted, ((0, 0),), "cpu", source_provider=provider)
    with pytest.raises(ValueError, match="physical expert rows"):
        TorchExpertTransfer.copy_experts(
            None, None, destinations, (), "cpu", source_provider=provider,
            resident_weights=destinations, resident_loads=((2, 0),),
        )
