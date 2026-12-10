# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass


@dataclass(frozen=True)
class ExpertOwnerLayout:
    """Uniform contiguous canonical shards, independent of resident slots.

    Rank is an EP group rank, never a device index or a TP-local rank.
    Only complete experts are represented; expert-internal TP is unsupported.
    """

    num_experts: int
    ep_size: int = 1
    ep_rank: int = 0

    def __post_init__(self) -> None:
        for name in ("num_experts", "ep_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.ep_rank) is not int or not 0 <= self.ep_rank < self.ep_size:
            raise ValueError("ep_rank must be an EP group rank in [0, ep_size)")
        if self.num_experts % self.ep_size:
            raise ValueError("canonical expert ownership requires uniform contiguous shards")

    @property
    def num_owned_experts(self) -> int:
        return self.num_experts // self.ep_size

    @property
    def expert_ids(self) -> range:
        start = self.ep_rank * self.num_owned_experts
        return range(start, start + self.num_owned_experts)

    def owner_of(self, expert_id: int) -> int:
        if type(expert_id) is not int or not 0 <= expert_id < self.num_experts:
            raise ValueError(f"global expert ID must be in [0, {self.num_experts}); got {expert_id!r}")
        return expert_id // self.num_owned_experts

    def owns(self, expert_id: int) -> bool:
        return self.owner_of(expert_id) == self.ep_rank

    def local_row(self, expert_id: int) -> int:
        if not self.owns(expert_id):
            raise KeyError(f"global expert {expert_id} is not owned by EP rank {self.ep_rank}")
        return expert_id - self.expert_ids.start

    def global_id(self, local_row: int) -> int:
        if type(local_row) is not int or not 0 <= local_row < self.num_owned_experts:
            raise ValueError("owner-local row is outside the canonical shard")
        return self.expert_ids.start + local_row
