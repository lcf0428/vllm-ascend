# SPDX-License-Identifier: Apache-2.0
"""Binding integration: global planning is deterministic and cannot publish."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import TorchExpertTransfer
from vllm_ascend.distributed.expert_transfer.global_routing import RankRoutingSnapshot
from vllm_ascend.distributed.expert_transfer.global_store.directory import CanonicalExpertDirectory
from vllm_ascend.distributed.expert_transfer.global_store.provider import GlobalExpertSourceProvider
from vllm_ascend.distributed.expert_transfer.multi_card_planner import ExpertResidency


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp8"])
@pytest.mark.parametrize("use_dp", [False, True], ids=["TP-EP", "DP-EP"])
@pytest.mark.parametrize("ep_size", [2, 4])
def test_all_ranks_plan_identically_and_native_byte_loads_follow_proposals(
    expert_factory, native_runtime, monkeypatch, kind, use_dp, ep_size
):
    layers = [
        expert_factory(kind, experts=24, ep_size=ep_size, ep_rank=rank, use_dp=use_dp)[0]
        for rank in range(ep_size)
    ]
    peers = [layer._expert_offload_binding for layer in layers]
    directory = CanonicalExpertDirectory(peers[0].layer_key, 24, ep_size, peers[0].adapter.output_names)
    for layer, binding in zip(layers, peers):
        binding.initialize_storage(layer)
        binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
        directory.publish(binding.layer_key, binding.host_store)
    directory.seal()
    provider = GlobalExpertSourceProvider(directory)
    for binding in peers:
        binding.set_source_provider(provider)
        assert binding.lrc.cache_size == ep_size * binding.num_slots
    previous = ExpertResidency.from_owner_shards(peers[0].layer_key, 24, ep_size, 2)
    copy = Mock(wraps=TorchExpertTransfer.copy_experts)
    monkeypatch.setattr(TorchExpertTransfer, "copy_experts", copy)
    for round_idx, active in enumerate([(20, 21, 22, 23), (23, 22, 21, 20), (0, 1, 2, 3)]):
        snapshots = [
            RankRoutingSnapshot.from_cpu(
                rank, torch.tensor([active[:2], active[2:]]), num_tokens=2 if rank == 0 else 0,
                router_scores=torch.tensor([[0.6, 0.4], [0.7, 0.3]]),
            )
            for rank in range(ep_size)
        ]
        old_maps = [binding.mapping.host_map.clone() for binding in peers]
        old_weights = [{name: tensor.float().clone() for name, tensor in binding.resident.items()} for binding in peers]
        copy.reset_mock()
        plans = [
            binding.plan_global_expert_loads(snapshots[rank:] + snapshots[:rank], previous)
            for rank, binding in enumerate(peers)
        ]
        copy.assert_not_called()
        assert all(plan == plans[0] for plan in plans)
        assert previous.per_rank_experts == tuple(binding.slot_to_expert for binding in peers)
        for binding, old_map, old_weight in zip(peers, old_maps, old_weights):
            torch.testing.assert_close(binding.mapping.host_map, old_map)
            for name in binding.resident:
                torch.testing.assert_close(binding.resident[name].float(), old_weight[name])
            assert binding.lrc.layer_step(0) == 2 * (round_idx + 1)
            assert tuple(binding.owner_layout.expert_ids) == tuple(
                range(
                    binding.owner_layout.ep_rank * (24 // ep_size),
                    (binding.owner_layout.ep_rank + 1) * (24 // ep_size),
                )
            )
        for peer in peers[1:]:
            np.testing.assert_array_equal(peer.lrc.layer_states[0].ema, peers[0].lrc.layer_states[0].ema)
            assert peer.lrc.layer_states[0].last_used == peers[0].lrc.layer_states[0].last_used
        if round_idx == 1:
            assert all(plan.local_loads(rank) == () for rank, plan in enumerate(plans))
        # Explicit test-only application simulates an external coordinator.
        # The production path still has no distributed READY/commit protocol.
        for rank, binding in enumerate(peers):
            plan = plans[rank]
            binding.load_resident(plan.per_rank_experts[rank], plan.local_loads(rank))
            for name, tensor in binding.resident.items():
                storage = tensor.untyped_storage()
                physical = torch.empty(0, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(),), (1,))
                size = binding.host_store.prepared[name].expert_bytes
                for slot, eid in enumerate(binding.slot_to_expert):
                    torch.testing.assert_close(
                        physical[slot * size : (slot + 1) * size], provider.source(eid, name).byte_view
                    )
        previous = plans[0].residency
    for layer, binding in zip(layers, peers):
        with pytest.raises(NotImplementedError, match="distributed expert dispatch"):
            binding.prepare(layer, None)


def test_global_planning_uses_current_lrc_router_and_tie_break_order(expert_factory):
    layer, _ = expert_factory(
        experts=12, ep_size=2, cache_recent_weight=0, cache_ema_weight=0, cache_router_weight=1, cache_age_weight=0
    )
    binding = layer._expert_offload_binding
    binding.initialize_storage(layer)
    previous = ExpertResidency.from_owner_shards(binding.layer_key, 12, 2, 2)
    binding.lrc.layer_states[0].router_score[0] = 0.9
    binding.lrc.layer_states[0].router_score[1] = 0.1
    plan = binding.plan_global_expert_loads(
        [RankRoutingSnapshot(1, ()), RankRoutingSnapshot(0, ((2, 8),), ((0.5, 0.5),))], previous
    )
    assert binding.lrc.choose_victims(0, {0: 0, 1: 1}, {2, 8}, 1) == [1]
    assert plan.per_rank_experts == ((0, 2), (8, 7))
    assert plan.local_loads(0) == ((2, 1),)
    assert binding.slot_to_expert == (0, 1)


@pytest.mark.parametrize("mismatch", ["model", "role", "layer", "experts", "ranks", "slots", "local"])
def test_previous_snapshot_must_match_namespace_geometry_and_local_committed_slots(expert_factory, mismatch):
    layer, _ = expert_factory(experts=24, ep_size=2, ep_rank=1)
    binding = layer._expert_offload_binding
    binding.initialize_storage(layer)
    key = binding.layer_key
    if mismatch == "model":
        key = replace(key, model_id="different-model")
    elif mismatch == "role":
        key = replace(key, role="draft")
    elif mismatch == "layer":
        key = replace(key, layer_name="model.layers.99.mlp.experts")
    previous = ExpertResidency.from_owner_shards(
        key, 16 if mismatch == "experts" else 24, 4 if mismatch == "ranks" else 2, 1 if mismatch == "slots" else 2
    )
    if mismatch == "local":
        previous = ExpertResidency(key, 24, ((0, 1), (13, 12)))
    with pytest.raises(ValueError, match="previous global residency"):
        binding.plan_global_expert_loads([RankRoutingSnapshot(0, ()), RankRoutingSnapshot(1, ())], previous)
    assert binding.lrc.layer_step(0) == 0
    assert binding.slot_to_expert == (12, 13)


@pytest.mark.parametrize("failure", ["missing-rank", "duplicate-rank", "missing-scores", "invalid-late-scores"])
def test_bad_global_round_never_partially_observes_or_publishes(expert_factory, failure):
    layer, _ = expert_factory(experts=12, ep_size=2)
    binding = layer._expert_offload_binding
    binding.initialize_storage(layer)
    previous = ExpertResidency.from_owner_shards(binding.layer_key, 12, 2, 2)
    snapshots = [RankRoutingSnapshot(0, ((2, 3),), ((0.4, 0.6),)), RankRoutingSnapshot(1, ())]
    if failure == "missing-rank":
        snapshots.pop()
    elif failure == "duplicate-rank":
        snapshots[1] = snapshots[0]
    elif failure == "missing-scores":
        snapshots[0] = RankRoutingSnapshot(0, ((2, 3),))
    else:
        snapshots[1] = RankRoutingSnapshot(1, ((4, 5),), ((0.1, float("nan")),))
    with pytest.raises(ValueError):
        binding.plan_global_expert_loads(snapshots, previous)
    assert binding.lrc.layer_step(0) == 0
    assert not any(binding.lrc.layer_states[0].freq)
    assert binding.slot_to_expert == (0, 1)


def test_overflow_observes_real_tokens_but_never_loads_or_publishes(expert_factory, monkeypatch):
    layer, _ = expert_factory(experts=12, ep_size=2)
    binding = layer._expert_offload_binding
    binding.initialize_storage(layer)
    previous = ExpertResidency.from_owner_shards(binding.layer_key, 12, 2, 2)
    copy = Mock()
    monkeypatch.setattr(TorchExpertTransfer, "copy_experts", copy)
    snapshots = [
        RankRoutingSnapshot(0, ((0, 1), (2, 3), (4, 5)), ((0.5, 0.5),) * 3),
        RankRoutingSnapshot(1, ()),
    ]
    old_map = binding.mapping.host_map.clone()
    plan = binding.plan_global_expert_loads(snapshots, previous)
    assert plan.unassigned == (4, 5) and not plan.fits_capacity
    with pytest.raises(ValueError, match="coordinated fallback"):
        plan.local_loads(0)
    copy.assert_not_called()
    assert binding.lrc.layer_step(0) == 3
    assert binding.slot_to_expert == (0, 1)
    torch.testing.assert_close(binding.mapping.host_map, old_map)
