# Canonical Host ownership and NPU residency

## Scope

Expert offload separates three independent spaces:

| Space | Size per layer | Meaning |
| --- | --- | --- |
| Global logical experts | `E` | Router IDs, LRC history and canonical lookup keys |
| Canonical owner shard | `E/P` per EP rank | Fixed checkpoint rows and their prepared Host bytes |
| Resident cache | `S` per EP rank | Mutable NPU slots; each slot records a global logical expert |
| Complete owner pool | `E/P` in each of two buffers | Eager weights for this rank's fixed owner shard |

`P` is the static EP size. `S=expert_offload_config.num_device_experts`
remains a per-worker capacity. Cache placement does not change canonical ownership.

The single-worker path uses this separation in production. Global source lookup,
publication validation and nonzero-owner pools are implemented as process-local
building blocks. The [deterministic planner and global LRC adapter](expert_offload_planning.md)
are also implemented. The [multi-worker eager coordinator](expert_offload_eager.md)
supplies process-shared bootstrap, bounded staging, READY and AllToAll dispatch.
An EP binding requires an initialized coordinator before it can dispatch.

## Configuration

This step adds no user-facing configuration keys or environment variables.
Keep using the typed [expert offload configuration](../../user_guide/configuration/additional_config.md#expert_offload_config).

- `host_storage.mode="local"` remains the default: TP=DP=1 with EP disabled.
- `host_storage.mode="global_sharded"` describes fixed static EP ownership.
  Startup admits TP>1/DP1 and TP1/DP>1 eager execution in one container.
- `num_device_experts=S` controls resident slots, not the Host shard or owner pool.
  Global capacity is `P*S`; require `top_k <= P*S < E`.
- Global ownership requires `E % P == 0` and upstream
  `parallel_config.expert_placement_strategy="linear"` (the upstream default).
  Round-robin placement is rejected. No additional offload placement switch exists.
- `protected_positions` and `suffix_experts` keep their existing DSpark meanings.
  This storage work does not enable DSpark with distributed offload.
- Source-branch transport, backing, RDMA, staging, graph and shared-memory keys
  remain unsupported. The directory does not automatically create these resources.

## Fixed ownership and checkpoint rows

`ExpertOwnerLayout(E, P, r)` is immutable and uses an **EP group rank** `r`.
It does not derive rank from a device ordinal, physical TP rank or local DP size.
For uniform contiguous shards:

```text
owner(e) = e // (E/P)
owned IDs on r = [r*(E/P), (r+1)*(E/P))
owner-local row(e) = e - r*(E/P), only when owner(e) == r
```

A foreign expert passed to an owner-local store raises an error instead of
wrapping to a local row. Raw MXFP loading converts global IDs to local rows only
inside the Host store/adapter boundary.

Global bindings use the native `RoutedExperts.global_num_experts` and validate
the existing `expert_map_manager`: EP size/rank, global/local counts, linear
placement and expert-internal TP=1. Fused shared experts are rejected. These
checks protect the complete-expert checkpoint layout; they do not establish
distributed process-group membership.

`topology`, `ep_rank` and `layer_key` are internal constructor inputs.
They are not additional-config keys. Global bindings require an explicit topology
and model/role/layer namespace. Existing single-worker construction stays valid.

## Native Host byte sources

`HostExpertStore` owns one canonical shard. Checkpoint fields must be CPU tensors
with exactly `E/P` rows. Native conversion still uses one bounded expert at a
time and the target's original MXFP processing functions.

Each `PreparedExpertTensor` records uniform byte rows, optional shorter tail
chunks and a `NativeExpertLayout`:

- semantic shape and stride for one expert;
- dtype and NPU storage format;
- exact physical bytes, including NZ padding and packed scales.

All experts in a field must have the same native layout. Native NPU conversion
still requires zero-offset tensors so that complete physical storage can be read.
Chunk sources may be shifted CPU views: `ExpertByteSpan` records the allocation,
offset relative to its data pointer and exact length. It validates CPU uint8
contiguity and both view and storage bounds, and retains the allocation.

Publishing a row in a 32-expert chunk does not publish/copy all 32 experts.
The native field names are `w13_weight`, `w2_weight`,
`w13_weight_scale`, and `w2_weight_scale`, without the source branch's
`w13`/`w2` aliases.

## Directory and providers

`CanonicalExpertDirectory` is scoped by
`ExpertLayerKey(model_id, role, layer_name, layout_version)`.
The caller owns the model-execution namespace; the single-worker default is
local to its worker. Global callers must supply it explicitly.

Publication validates a complete owner shard before exposing any part of it:

1. The model, role, layer, version and global owner geometry match.
2. The owner rank has not already published.
3. All required native fields and layout metadata exist.
4. Every field has exactly the owner shard's expert count.
5. Owners agree on shapes, strides, dtype, format and byte counts.
6. Byte spans are bounded and fields do not overlap.

`seal()` requires every EP owner and every global logical expert exactly once.
Lookup is unavailable before sealing. No further publication is permitted.
Directory descriptors are immutable after publication; callers must keep the
canonical weight bytes unchanged.

`LocalExpertSourceProvider` resolves only this rank's canonical experts.
`GlobalExpertSourceProvider` resolves any expert from a sealed directory of
already mapped allocations. It retains those allocations; it does not exchange
manifests, map OS regions, register memory or open network connections.

A binding can attach a provider only after native preparation, and only when
the namespace, global owner geometry and complete native layouts match.
Attaching a provider does not change resident weights or their mapping.

## Transfers and owner pools

`TorchExpertTransfer` consumes global expert IDs and independent destination
slot IDs. Before submitting a prepared batch it validates the complete tensor
bundle, source byte counts, destination/source slot bounds, zero-offset device
storage, physical capacity and duplicate destination writes. NPU async H2D
requires pinned source bytes. Adjacent copies merge only inside one allocation
and field. Partial ACL submission failure still drains the stream.

Prepared CPU contract copies also copy physical storage bytes, preserving
padding and scales without repeating quantization conversion.

A binding validates that every changed slot has a matching load and that the
load plan agrees with the proposed mapping. It publishes its local map only after
the synchronous copy succeeds. Distributed execution calls materialize and
commit separately, with all-rank READY between them; failed loads poison the
coordinator until the workers restart.

The complete owner pool allocates `E/P` rows per buffer, never `E` global rows.
For each resident `(slot, expert_id)`:

- if this rank owns the expert, copy it D2D to `owner.local_row(expert_id)`;
- otherwise, exclude it from owner-pool D2D reuse;
- load missing owned experts from this rank's canonical Host store.

The pool compatibility key includes the immutable owner layout.
Existing two-buffer prefetch, stream joins, graph fencing, retry invalidation
and immutable layer reuse are preserved.

For `E=12, P=2, S=2, r=1`, canonical IDs are `6..11`.
If resident slots contain `[2,7]`, expert 2 still belongs to owner 0.
The complete owner pool contains `[6,7,8,9,10,11]`: copy slot 1 to row 1
and fetch the other five owned experts from Host.

## CPU validation

Run the affected suite in the repository's CPU mock environment:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m pytest -q \
  tests/ut/distributed/expert_transfer tests/ut/test_ascend_config.py
```

A task-specific launcher using the CPU mock setup outlined in
[the topology testing guide](expert_offload_topology.md)
isolates NPU discovery and the container's A5 build metadata. It changes only
the current test process.

The new tests cover:

| Area | Cases |
| --- | --- |
| Ownership | EP1/2/4, nonzero ranks, ID round trips, foreign IDs, invalid dimensions |
| Native regions | shifted chunk views, short tails, physical padding, bounds and malformed rows |
| Directory | all-owner coverage, duplicate/missing owners, native fields, namespaces, layout agreement, overlapping fields |
| Providers | lookup before seal, allocation retention, compatible attachment, unmapped foreign experts |
| Integration | MXFP4/MXFP8; TP-only and DP-only with real 2/3/4/8-rank Gloo exchanges; mixed, all-foreign and all-owned residents |
| Owner pool | owner-local output order, D2D filtering, exact H2D/D2D byte counts and reuse |
| Failure | invalid copy/storage/slot plans rejected before writes; mapping unchanged on failed loads |
| Regression | existing eager, graph callback, DSpark, LRC and two-buffer lifecycle tests |

CPU mocks establish these data and lifecycle contracts, not collective or NPU
correctness. Hardware validation remains required before enabling global runtime:

1. Validate actual EP membership/rank order against native checkpoint ownership.
2. Compare owner and resident bytes after H2D for every native field and format.
3. Compare eager outputs with offload disabled for both topology families, including TP1/DP4 and TP4/DP1.
4. Exercise zero-token and zero-miss ranks, all-rank failure/READY and no partial commit.
5. Verify prefill/decode and graph/eager transitions after global routing exists.
6. Measure Host PSS/pinned memory, NPU pool residency and shutdown drain before
   making memory or performance claims.
