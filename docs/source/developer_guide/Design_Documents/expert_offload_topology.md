# Expert offload topology and capacity validation

## Scope

Typed Host ownership, static-EP topology and per-worker capacity are shared
by the single-worker path and the [multi-worker eager runtime](expert_offload_eager.md).
Runtime startup admits TP>1/DP1 and TP1/DP>1 in one container with eager execution.
The actual EP group size and native expert layout determine ownership and capacity. Global graphs and speculative execution are not enabled.

The new user-facing key is
`expert_offload_config.host_storage.mode` (`local` by default).
It cannot be inferred from TP/DP alone: a distributed topology does not
implicitly opt a model into canonical shared Host ownership.
Use additional config rather than environment variables, and derive EP size
from upstream parallel config rather than adding duplicate size or enable flags.

## Invariants

1. Host ownership and NPU residency have different identities and lifetimes.
2. `num_device_experts=S` counts slots per layer per EP worker.
3. Static EP spans physical TP times global DP; local DP size and TP-only
   `world_size` do not replace global DP.
4. Only TP=1 or DP=1 is in scope. PP=PCP=DCP=1; EP must be explicit for
   `global_sharded`; EPLB and elastic EP are unsupported.
5. With `E` global experts and `P` EP workers, global resident capacity is
   `C=P*S`, `top_k <= C < E`, and a uniform owner shard contains `E/P`
   experts. `E` must be divisible by `P`.
6. Pure topology/layer validation is not proof of runtime support. Actual startup
   requires TP>1/DP1 or TP1/DP>1 and eager execution for `global_sharded`.
7. Existing local configurations and DSpark routing defaults retain their
   runtime behavior. Omitting topology from layer validation is permitted only
   for the existing local path.
8. No configured backend may be silently ignored. Source-only transport,
   backing, legacy multi-card, and graph keys are not exposed in this step.

Actual EP/MC2 rank order, expert-internal TP layout, tensor storage, and
cross-rank configuration agreement require initialized distributed/runtime
state. They are intentionally deferred to the corresponding implementation;
the configuration resolver performs no collectives or device work.

## CPU regression plan

Use the existing unit-test harness with device functions mocked. Run from the
repository root inside the designated development container:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/distributed/expert_transfer/test_expert_offload_config.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/distributed/expert_transfer tests/ut/test_ascend_config.py
```

The standard harness selects CPU mocks when NPU discovery is unavailable.
For an explicitly CPU-only run on a host exposing NPUs, run pytest in a process
where only the harness's `npu-smi info` discovery is mocked as unavailable;
keep other subprocess calls unchanged. Generic AscendConfig tests assume an A2
build profile; mock that profile only within the pytest process when testing an
A5-built package. The expert-offload fixture independently selects the A5
capability needed by its own cases. Do not alter global device visibility,
shared services, or installed packages.

| Area | Cases | Expected result |
| ---- | ---- | ---- |
| Parsing | Omitted host storage; typed nested object; string bool/int coercion; serialization round trip | Local default and existing coercion are preserved; config is immutable |
| Invalid input | Unknown mode/key; missing/zero slots; disabled offload with global ownership | Configuration error |
| Topology parsing | TP=1 or DP=1, with positive sizes, explicit EP and global ownership | EP size is TP times global DP; global runtime requires EP>1 |
| Invalid topology | Combined TP>1/DP>1; PP/PCP/DCP>1; missing EP; local mode with TP/DP/EP; EPLB/elastic; invalid sizes | Clear validation error |
| Capacity | EP4/S32/E256; S below per-row top-k but sufficient global capacity; C below top-k or equal to E | Correct global capacity without an extra EP division |
| Ownership | E not divisible by EP; local owner count incorrectly set to resident slots | Validation error |
| Runtime admission | Global topology through AscendConfig validation | TP>1/DP1 and TP1/DP>1 eager are admitted; single-worker global storage is rejected |
| Compatibility | Existing configuration, LRC, transfer, pool, graph-hook, and Ascend config tests | Existing behavior passes |

Run format/lint checks and `git diff --check`. Validate the changed Markdown
and its relative links. Full documentation build is optional if the documentation
toolchain is unavailable; report that limitation.

## Hardware validation after distributed runtime implementation

CPU mocks establish configuration semantics, not NPU numerical correctness or
collective behavior. Complete the following acceptance on reserved hardware
before claiming numerical support:

- Single-card eager and FULL decode regression for W4A8MXFP/W8A8MXFP.
- TP1/DP2, TP2/DP1, TP1/DP4 and TP4/DP1: real prefill/decode and comparison with
  the same quantized model without offload.
- Consistent startup failure on all workers for invalid combinations.
- Runtime group size/order and expert-internal full-weight layout validation.
- Zero-token ranks, capacity overflow, load failure, READY, and coordinated
  eager/graph transitions.

TP>1 with DP>1, new quantization methods, and optional transport backends need
their own design and evidence. Do not infer their correctness from these tests.
