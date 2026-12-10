# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class ExpertLayerKey:
    """Namespace supplied by one model execution, with a versioned layout."""

    model_id: str
    role: str
    layer_name: str
    layout_version: int = 1

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value for value in (self.model_id, self.role, self.layer_name)):
            raise ValueError("expert layer model_id, role and layer_name must be nonempty strings")
        if type(self.layout_version) is not int or self.layout_version < 1:
            raise ValueError("expert layout_version must be a positive integer")


@dataclass(frozen=True)
class NativeExpertLayout:
    """One expert's semantic view and physical byte count after conversion."""

    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str
    storage_format: int | None
    expert_bytes: int

    def __post_init__(self) -> None:
        if type(self.expert_bytes) is not int or self.expert_bytes <= 0:
            raise ValueError("native expert_bytes must be a positive integer")
        if not self.dtype or not self.shape or len(self.shape) != len(self.stride):
            raise ValueError("native expert shape, stride and dtype must describe one expert")
        if any(type(size) is not int or size < 1 for size in self.shape):
            raise ValueError("native expert shape dimensions must be positive integers")
        if any(type(step) is not int or step < 0 for step in self.stride):
            raise ValueError("native expert strides must be non-negative integers")


@dataclass(frozen=True)
class ExpertByteSpan:
    """A bounded byte view retaining its allocation, including shifted chunks.

    byte_offset is relative to allocation.data_ptr(), not the untyped storage
    base. Publishing one expert must never copy the whole backing storage.
    """

    allocation: torch.Tensor = field(repr=False, compare=False)
    byte_offset: int
    nbytes: int

    def __post_init__(self) -> None:
        data = self.allocation
        if data.device.type != "cpu" or data.dtype != torch.uint8 or not data.is_contiguous():
            raise ValueError("expert byte spans require contiguous CPU uint8 allocations")
        if (
            type(self.byte_offset) is not int
            or self.byte_offset < 0
            or type(self.nbytes) is not int
            or self.nbytes <= 0
        ):
            raise ValueError("expert byte offset and size must be non-negative/positive integers")
        if self.byte_offset + self.nbytes > data.numel():
            raise ValueError("expert byte span exceeds its allocation view")
        if data.storage_offset() + data.numel() > data.untyped_storage().nbytes():
            raise ValueError("expert allocation view exceeds its physical storage")

    @property
    def data_ptr(self) -> int:
        return self.allocation.data_ptr() + self.byte_offset

    @property
    def byte_view(self) -> torch.Tensor:
        return self.allocation.view(-1).narrow(0, self.byte_offset, self.nbytes)


@dataclass(frozen=True)
class ExpertTensorSource:
    name: str
    layout: NativeExpertLayout
    span: ExpertByteSpan

    def __post_init__(self) -> None:
        if not self.name or self.span.nbytes != self.layout.expert_bytes:
            raise ValueError("expert tensor source must match its native field layout")


@dataclass(frozen=True)
class CanonicalExpertBundle:
    layer: ExpertLayerKey
    expert_id: int
    owner: int
    fields: tuple[ExpertTensorSource, ...]
