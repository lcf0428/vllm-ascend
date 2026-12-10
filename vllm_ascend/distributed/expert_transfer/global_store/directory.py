# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

from .owner import ExpertOwnerLayout
from .types import CanonicalExpertBundle, ExpertLayerKey, ExpertTensorSource

if TYPE_CHECKING:
    from vllm_ascend.distributed.expert_transfer.expert_offload_manager import HostExpertStore


class CanonicalExpertDirectory:
    """Validate complete owner publication before permitting arbitrary residency.

    This directory holds process-local mappings, not a distributed transport.
    A later bootstrap must exchange and map owner regions before exposing them.
    Publication is atomic per shard and immutable after seal().
    """

    def __init__(self, layer_key: ExpertLayerKey, num_experts: int, ep_size: int, tensor_names: tuple[str, ...]):
        self.layer_key = layer_key
        self.owner_layout = ExpertOwnerLayout(num_experts, ep_size)
        if not tensor_names or len(set(tensor_names)) != len(tensor_names) or not all(tensor_names):
            raise ValueError("canonical tensor names must be nonempty and unique")
        self.tensor_names = tensor_names
        self._bundles: dict[int, CanonicalExpertBundle] = {}
        self._sources: dict[tuple[int, str], ExpertTensorSource] = {}
        self._published_owners: set[int] = set()
        self._layouts = None
        self._layout_by_name = None
        self._sealed = False

    @property
    def sealed(self) -> bool:
        return self._sealed

    @property
    def layouts(self):
        if not self._sealed:
            raise RuntimeError("canonical expert directory is not sealed")
        return self._layout_by_name

    def publish(self, layer_key: ExpertLayerKey, store: HostExpertStore) -> None:
        if self._sealed:
            raise RuntimeError("cannot publish into a sealed canonical expert directory")
        if layer_key != self.layer_key:
            raise ValueError("canonical publication model, role, layer or layout version mismatch")
        owner = store.owner_layout
        if (owner.num_experts, owner.ep_size) != (self.owner_layout.num_experts, self.owner_layout.ep_size):
            raise ValueError("canonical publication has a different global owner layout")
        if owner.ep_rank in self._published_owners:
            raise ValueError(f"duplicate canonical publication for EP owner {owner.ep_rank}")
        if set(store.prepared) != set(self.tensor_names):
            raise ValueError("canonical publication must contain the complete native tensor bundle")
        layouts = tuple((name, store.prepared[name].layout) for name in self.tensor_names)
        if any(layout is None for _, layout in layouts):
            raise ValueError("canonical publication requires native layout metadata")
        if any(item.num_experts != owner.num_owned_experts for item in store.prepared.values()):
            raise ValueError("canonical publication expert count differs from its owner shard")
        if self._layouts is not None and self._layouts != layouts:
            raise ValueError("canonical owners have incompatible native expert layouts")

        bundles = {}
        sources = {}
        intervals = []
        for expert_id in owner.expert_ids:
            fields = tuple(
                ExpertTensorSource(name, store.prepared[name].layout, store.source(expert_id, name))
                for name in self.tensor_names
            )
            bundles[expert_id] = CanonicalExpertBundle(self.layer_key, expert_id, owner.ep_rank, fields)
            for source in fields:
                sources[expert_id, source.name] = source
                intervals.append((source.span.data_ptr, source.span.data_ptr + source.span.nbytes))
        intervals.sort()
        if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("canonical publication contains overlapping expert fields")
        # Do not expose part of a malformed shard.
        self._bundles.update(bundles)
        self._sources.update(sources)
        self._published_owners.add(owner.ep_rank)
        self._layouts = layouts

    def seal(self) -> None:
        if self._published_owners != set(range(self.owner_layout.ep_size)):
            raise ValueError("canonical directory is missing owner publications")
        if set(self._bundles) != set(range(self.owner_layout.num_experts)):
            raise ValueError("canonical directory does not cover every global expert exactly once")
        self._layout_by_name = MappingProxyType(dict(self._layouts))
        self._sealed = True

    def bundle(self, expert_id: int) -> CanonicalExpertBundle:
        if not self._sealed:
            raise RuntimeError("canonical expert directory is not sealed")
        self.owner_layout.owner_of(expert_id)
        return self._bundles[expert_id]

    def source(self, expert_id: int, name: str) -> ExpertTensorSource:
        self.bundle(expert_id)
        return self._sources[expert_id, name]
