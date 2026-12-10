# SPDX-License-Identifier: Apache-2.0
"""Global routing must preserve the current token-based LRC exactly."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
import torch

from vllm_ascend.distributed.expert_transfer.global_routing import RankRoutingSnapshot, merge_rank_routes
from vllm_ascend.distributed.expert_transfer.lrc_policy import LRCExpertCachePolicy


def make_policy(**options):
    return LRCExpertCachePolicy(
        **(dict(num_layers=1, num_experts=8, cache_size=4, topk=2, recent_window=2, ema_beta=0.5) | options)
    )


def assert_same_history(actual, expected):
    left, right = actual.layer_states[0], expected.layer_states[0]
    assert left.step == right.step
    assert left.freq == right.freq
    assert left.last_used == right.last_used
    assert left.router_score == right.router_score
    assert left.recent_queue == right.recent_queue
    np.testing.assert_array_equal(left.ema, right.ema)
    assert [actual.hotness(0, eid) for eid in range(8)] == [expected.hotness(0, eid) for eid in range(8)]


def test_fixed_rank_token_order_matches_existing_lrc_with_duplicates_invalid_ids_and_padding():
    rank0 = RankRoutingSnapshot.from_cpu(
        0, torch.tensor([[1, 1], [-1, 2], [6, 7]]), num_tokens=2,
        router_scores=torch.tensor([[0.1, 0.2], [float("nan"), 0.3], [0.4, 0.5]], dtype=torch.float64),
    )
    rank1 = RankRoutingSnapshot.from_cpu(
        1, torch.tensor([[3, 4], [-1, -1], [5, 6]]), num_tokens=2,
        router_scores=torch.tensor([[0.6, 0.7], [float("nan"), float("inf")], [0.8, 0.9]], dtype=torch.float64),
    )
    merged = merge_rank_routes([rank1, rank0], ep_size=2, num_experts=8, top_k=2)
    assert merged.counts == (0, 2, 1, 1, 1, 0, 0, 0)
    assert merged.real_tokens_by_rank == (2, 2)
    assert merged.observed_tokens_by_rank == (2, 1)
    actual, reference = make_policy(), make_policy()
    assert merged.observe_lrc(actual) == {1, 2, 3, 4}
    reference.observe(0, [[1, 1], [-1, 2], [3, 4]], [[0.1, 0.2], [float("nan"), 0.3], [0.6, 0.7]])
    assert_same_history(actual, reference)
    assert actual.layer_step(0) == 3
    assert actual.layer_states[0].freq == [0, 0, 1, 1, 1, 0, 0, 0]
    assert actual.layer_states[0].router_score[1] == 0.2
    np.testing.assert_array_equal(actual.layer_states[0].ema[:5], [0.0, 0.125, 0.25, 0.5, 0.5])


def test_rank_arrival_order_cannot_change_history_or_counts():
    snapshots = [
        RankRoutingSnapshot(0, ((0, 1),), ((0.1, 0.2),)),
        RankRoutingSnapshot(1, (), None),
        RankRoutingSnapshot(2, ((1, 2), (2, 3)), ((0.3, 0.4), (0.5, 0.6))),
        RankRoutingSnapshot(3, ((4, 5),), ((0.7, 0.8),)),
    ]
    first = merge_rank_routes(snapshots, ep_size=4, num_experts=8, top_k=2)
    second = merge_rank_routes([snapshots[index] for index in [3, 1, 0, 2]], ep_size=4, num_experts=8, top_k=2)
    assert first == second
    policies = [make_policy(), make_policy()]
    first.observe_lrc(policies[0])
    second.observe_lrc(policies[1])
    assert_same_history(*policies)


def test_same_aggregated_counts_are_not_equivalent_to_ordered_token_observation():
    first = merge_rank_routes(
        [RankRoutingSnapshot(0, ((1,), (2,))), RankRoutingSnapshot(1, ((1,),))],
        ep_size=2, num_experts=8, top_k=1,
    )
    second = merge_rank_routes(
        [RankRoutingSnapshot(0, ((2,), (1,))), RankRoutingSnapshot(1, ((1,),))],
        ep_size=2, num_experts=8, top_k=1,
    )
    assert first.counts == second.counts
    left, right = make_policy(topk=1, router_weight=0.0), make_policy(topk=1, router_weight=0.0)
    first.observe_lrc(left)
    second.observe_lrc(right)
    assert left.layer_step(0) == right.layer_step(0) == 3
    assert not np.array_equal(left.layer_states[0].ema, right.layer_states[0].ema)
    assert left.layer_states[0].last_used != right.layer_states[0].last_used


def test_all_idle_padding_dummy_and_invalid_rows_never_age_history():
    policy = make_policy()
    policy.observe(0, [[1, 2]], [[0.4, 0.6]])
    reference = make_policy()
    reference.observe(0, [[1, 2]], [[0.4, 0.6]])
    snapshots = [
        RankRoutingSnapshot.from_cpu(0, torch.tensor([[6, 7]]), num_tokens=0),
        RankRoutingSnapshot(1, ((-1, 99),), ((float("nan"), float("inf")),)),
    ]
    merged = merge_rank_routes(snapshots, ep_size=2, num_experts=8, top_k=2)
    assert merged.counts == (0,) * 8
    assert merged.real_tokens_by_rank == (0, 1)
    assert merged.observed_tokens_by_rank == (0, 0)
    assert merged.observe_lrc(policy) == set()
    assert_same_history(policy, reference)


@pytest.mark.parametrize(
    "snapshots",
    [
        [], [RankRoutingSnapshot(0, ())],
        [RankRoutingSnapshot(0, ()), RankRoutingSnapshot(0, ())],
        [RankRoutingSnapshot(0, ()), RankRoutingSnapshot(2, ())],
        [RankRoutingSnapshot(0, ((1,),)), RankRoutingSnapshot(1, ())],
        [RankRoutingSnapshot(0, ((1, 2),), ((0.1, 0.2),)), RankRoutingSnapshot(1, ((3, 4),))],
        [RankRoutingSnapshot(0, ((1, 2),)), RankRoutingSnapshot(1, ((3, 4),), ((float("nan"), 0.4),))],
        [RankRoutingSnapshot(0, ((1, 2),)), RankRoutingSnapshot(1, ((3, 4),), ((0.3, float("inf")),))],
    ],
)
def test_invalid_global_snapshot_fails_before_any_lrc_update(snapshots):
    policy, reference = make_policy(), make_policy()
    with pytest.raises(ValueError):
        merge_rank_routes(snapshots, ep_size=2, num_experts=8, top_k=2).observe_lrc(policy)
    assert_same_history(policy, reference)


def test_missing_router_scores_fail_before_lrc_changes():
    policy, reference = make_policy(), make_policy()
    merged = merge_rank_routes([RankRoutingSnapshot(0, ((1, 2),))], ep_size=1, num_experts=8, top_k=2)
    with pytest.raises(ValueError, match="requires scores"):
        merged.observe_lrc(policy)
    assert_same_history(policy, reference)
    policy.router_weight = 0
    assert merged.observe_lrc(policy) == {1, 2}


@pytest.mark.parametrize("options", [{"num_experts": 9}, {"topk": 1}])
def test_lrc_geometry_must_match_before_observation(options):
    merged = merge_rank_routes([RankRoutingSnapshot(0, ((1, 2),))], ep_size=1, num_experts=8, top_k=2)
    policy = make_policy(**options)
    with pytest.raises(ValueError, match="vocabulary or top-k"):
        merged.observe_lrc(policy)
    assert policy.layer_step(0) == 0


@pytest.mark.parametrize("num_tokens", [-1, 3, True, 1.5])
def test_snapshot_requires_valid_explicit_real_row_metadata(num_tokens):
    with pytest.raises(ValueError, match="real num_tokens"):
        RankRoutingSnapshot.from_cpu(0, torch.tensor([[0, 1], [2, 3]]), num_tokens=num_tokens)


@pytest.mark.parametrize(
    "ids", [torch.ones(2, 2), torch.ones(2, 2, dtype=torch.bool), torch.ones(2, dtype=torch.int64)]
)
def test_snapshot_rejects_noninteger_or_nontwo_dimensional_ids(ids):
    with pytest.raises(ValueError):
        RankRoutingSnapshot.from_cpu(0, ids, num_tokens=1)


def test_snapshot_never_implicitly_copies_device_inputs():
    with pytest.raises(ValueError, match="CPU ID"):
        RankRoutingSnapshot.from_cpu(0, torch.empty((2, 2), device="meta", dtype=torch.int64), num_tokens=1)
    with pytest.raises(ValueError, match="CPU tensor"):
        RankRoutingSnapshot.from_cpu(
            0, torch.ones((2, 2), dtype=torch.int64), num_tokens=1,
            router_scores=torch.empty((2, 2), device="meta"),
        )


@pytest.mark.parametrize(
    "rank,ids,scores",
    [
        (-1, (), None), (True, (), None), (0, ((1.5, 2),), None),
        (0, ((True, 2),), None), (0, ((1, 2),), ((0.1,),)),
    ],
)
def test_rank_snapshot_validates_rank_ids_and_score_shape(rank, ids, scores):
    with pytest.raises(ValueError):
        RankRoutingSnapshot(rank, ids, scores)


def test_snapshots_own_values_in_reusable_host_buffers():
    ids = torch.tensor([[1, 2], [3, 4]])
    scores = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    snapshot = RankRoutingSnapshot.from_cpu(0, ids, num_tokens=1, router_scores=scores)
    ids.fill_(7)
    scores.fill_(1)
    assert snapshot.topk_ids == ((1, 2),)
    assert snapshot.router_scores[0][0] == pytest.approx(0.1)
    with pytest.raises(FrozenInstanceError):
        snapshot.ep_rank = 1
