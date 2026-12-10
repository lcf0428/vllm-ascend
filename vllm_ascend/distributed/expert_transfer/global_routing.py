# SPDX-License-Identifier: Apache-2.0
"""Validated host route snapshots and ordered observations for the current LRC.

This module performs no collective. A coordinator must supply every EP rank's
snapshot, including idle ranks, from the same layer and routing round.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .lrc_policy import LRCExpertCachePolicy


@dataclass(frozen=True)
class RankRoutingSnapshot:
    """Real token rows from one EP rank; tuples own the copied host values."""

    ep_rank: int
    topk_ids: tuple[tuple[int, ...], ...]
    router_scores: tuple[tuple[float, ...], ...] | None = None

    def __post_init__(self) -> None:
        if type(self.ep_rank) is not int or self.ep_rank < 0:
            raise ValueError("routing snapshot requires a nonnegative integer EP rank")
        rows = tuple(tuple(row) for row in self.topk_ids)
        if any(isinstance(eid, bool) or not isinstance(eid, Integral) for row in rows for eid in row):
            raise ValueError("logical route IDs must be integers")
        rows = tuple(tuple(int(eid) for eid in row) for row in rows)
        scores = None
        if self.router_scores is not None:
            scores = tuple(tuple(float(score) for score in row) for row in self.router_scores)
            if len(scores) != len(rows) or any(len(ids) != len(values) for ids, values in zip(rows, scores)):
                raise ValueError("router scores must have the same shape as route IDs")
        object.__setattr__(self, "topk_ids", rows)
        object.__setattr__(self, "router_scores", scores)

    @classmethod
    def from_cpu(
        cls,
        ep_rank: int,
        topk_ids: torch.Tensor,
        *,
        num_tokens: int,
        router_scores: torch.Tensor | None = None,
    ) -> "RankRoutingSnapshot":
        """Snapshot a real-row prefix, never synchronizing an NPU implicitly.

        The caller supplies unpadded row metadata. For dummy/profile/idle input,
        pass num_tokens=0 even if a padded tensor contains valid-looking IDs.
        """
        if topk_ids.device.type != "cpu" or topk_ids.ndim != 2:
            raise ValueError("routing snapshot requires a two-dimensional CPU ID tensor")
        if topk_ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("routing snapshot requires integer IDs")
        if type(num_tokens) is not int or not 0 <= num_tokens <= topk_ids.shape[0]:
            raise ValueError("real num_tokens must be within the padded row count")
        if router_scores is not None and (
            router_scores.device.type != "cpu" or router_scores.shape != topk_ids.shape
        ):
            raise ValueError("router scores must be a CPU tensor with the same shape as route IDs")
        return cls(
            ep_rank,
            tuple(tuple(row) for row in topk_ids[:num_tokens].tolist()),
            None if router_scores is None else tuple(tuple(row) for row in router_scores[:num_tokens].tolist()),
        )


@dataclass(frozen=True)
class GlobalRoutingSnapshot:
    """Complete, rank-ordered global routes and exact route multiplicities."""

    num_experts: int
    top_k: int
    topk_ids: tuple[tuple[int, ...], ...]
    router_scores: tuple[tuple[float, ...], ...] | None
    counts: tuple[int, ...]
    real_tokens_by_rank: tuple[int, ...]
    observed_tokens_by_rank: tuple[int, ...]

    def observe_lrc(self, policy: "LRCExpertCachePolicy", layer_idx: int = 0) -> set[int]:
        if policy.num_experts != self.num_experts or policy.topk != self.top_k:
            raise ValueError("global routing snapshot differs from the LRC expert vocabulary or top-k")
        if policy.router_weight and self.topk_ids and self.router_scores is None:
            raise ValueError("LRC router hotness requires scores for every observed rank")
        # One call over rank/token order exactly preserves the current per-token
        # window, EMA, last-used step, duplicate-route and router-score semantics.
        return policy.observe(
            layer_idx, self.topk_ids, self.router_scores if policy.router_weight else None
        )


def merge_rank_routes(
    snapshots: Sequence[RankRoutingSnapshot], *, ep_size: int, num_experts: int, top_k: int
) -> GlobalRoutingSnapshot:
    """Validate every rank before exposing any observation to LRC.

    Invalid route IDs are excluded from counts and router-score updates. A row
    with no valid route is omitted entirely, so padding/dummy rows do not age
    the LRC window or decay EMA. Partial invalid rows retain score positions.
    """
    for name, value in (("ep_size", ep_size), ("num_experts", num_experts), ("top_k", top_k)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    ranks = [snapshot.ep_rank for snapshot in snapshots]
    if sorted(ranks) != list(range(ep_size)):
        raise ValueError("global routing requires exactly one snapshot for every EP rank")
    ordered = sorted(snapshots, key=lambda snapshot: snapshot.ep_rank)
    counts = [0] * num_experts
    rows: list[tuple[int, ...]] = []
    score_rows: list[tuple[float, ...] | None] = []
    observed_tokens = []
    for snapshot in ordered:
        num_observed = 0
        for index, row in enumerate(snapshot.topk_ids):
            if len(row) != top_k:
                raise ValueError("route row width differs from the layer top-k")
            valid_positions = [position for position, eid in enumerate(row) if 0 <= eid < num_experts]
            if not valid_positions:
                continue
            scores = None if snapshot.router_scores is None else snapshot.router_scores[index]
            if scores is not None and any(not math.isfinite(scores[position]) for position in valid_positions):
                raise ValueError("valid routes require finite router scores")
            for position in valid_positions:
                counts[row[position]] += 1
            rows.append(row)
            score_rows.append(scores)
            num_observed += 1
        observed_tokens.append(num_observed)
    has_scores = any(row is not None for row in score_rows)
    if has_scores and any(row is None for row in score_rows):
        raise ValueError("router scores must cover every observed rank or be omitted everywhere")
    return GlobalRoutingSnapshot(
        num_experts=num_experts,
        top_k=top_k,
        topk_ids=tuple(rows),
        router_scores=tuple(row for row in score_rows if row is not None) if has_scores else None,
        counts=tuple(counts),
        real_tokens_by_rank=tuple(len(snapshot.topk_ids) for snapshot in ordered),
        observed_tokens_by_rank=tuple(observed_tokens),
    )
