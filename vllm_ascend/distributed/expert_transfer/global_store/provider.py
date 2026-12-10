# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from .directory import CanonicalExpertDirectory
from .types import ExpertByteSpan, ExpertLayerKey, NativeExpertLayout

if TYPE_CHECKING:
    from vllm_ascend.distributed.expert_transfer.expert_offload_manager import HostExpertStore


class ExpertSourceProvider(Protocol):
    """Resolve global logical IDs; destination resident slots are not owners."""

    layer_key: ExpertLayerKey
    num_experts: int
    ep_size: int

    @property
    def tensor_names(self) -> tuple[str, ...]: ...

    @property
    def is_prepared(self) -> bool: ...

    def field_layout(self, name: str) -> NativeExpertLayout: ...

    def source(self, expert_id: int, name: str) -> ExpertByteSpan: ...


class LocalExpertSourceProvider:
    """Read only this rank's canonical Host shard, using global expert IDs."""

    def __init__(self, host_store: HostExpertStore, layer_key: ExpertLayerKey | None = None):
        self.host_store = host_store
        self.layer_key = layer_key or ExpertLayerKey("worker-local", "backbone", "unbound")
        self.num_experts = host_store.owner_layout.num_experts
        self.ep_size = host_store.owner_layout.ep_size

    @property
    def tensor_names(self) -> tuple[str, ...]:
        return tuple(self.host_store.prepared) if self.is_prepared else self.host_store.names

    @property
    def is_prepared(self) -> bool:
        return bool(self.host_store.prepared)

    def field_layout(self, name: str) -> NativeExpertLayout:
        layout = self.host_store.prepared[name].layout
        if layout is None:
            raise ValueError(f"canonical field {name} has no native layout metadata")
        return layout

    def source(self, expert_id: int, name: str) -> ExpertByteSpan:
        return self.host_store.source(expert_id, name)


class GlobalExpertSourceProvider:
    """Read already mapped canonical regions after complete directory validation.

    No rank inference, networking, shared-memory registration or staging is
    performed here. The directory retains source allocations for its lifetime.
    """

    def __init__(self, directory: CanonicalExpertDirectory):
        if not directory.sealed:
            raise RuntimeError("global expert source provider requires a sealed directory")
        self.directory = directory
        self.layer_key = directory.layer_key
        self.num_experts = directory.owner_layout.num_experts
        self.ep_size = directory.owner_layout.ep_size

    @property
    def tensor_names(self) -> tuple[str, ...]:
        return self.directory.tensor_names

    @property
    def is_prepared(self) -> bool:
        return True

    def field_layout(self, name: str) -> NativeExpertLayout:
        return self.directory.layouts[name]

    def source(self, expert_id: int, name: str) -> ExpertByteSpan:
        return self.directory.source(expert_id, name).span
