# Multi-worker eager expert offload

## Scope and validation status

The eager runtime connects the existing owner storage, global routing snapshots,
LRC and deterministic placement planner. Supported runtime topologies are
TP>1/DP1 and TP1/DP>1 with static EP size P=TP*DP, in one container and PID
namespace on Ascend 950. Runtime admission follows the actual EP group size.
The native quantization methods remain W4A8MXFP and W8A8MXFP.

CPU tests use real 2/3/4/8-process Gloo exchanges with native-layout and ACL doubles.
They verify physical bytes and deterministic weighted outputs, not real NPU GMM
precision or full-model accuracy. Separate hardware checks on the target stack
used a generated three-layer Qwen3MoE MXFP4 checkpoint (H=1024, I=256, E=8,
top-k=2, one resident slot per worker). TP4/DP1 and TP1/DP4 each matched all
62 generated token IDs and selected-token logprobs exactly across seven requests,
with both owner and resident execution observed. TP2/DP1 and TP1/DP2
also matched all 27 generated tokens and selected-token logprobs exactly across
three requests each, using the same reference policy.

Those checks used a test-only worker extension to select AllToAll in both
reference and offload workers. The ordinary automatic MC2 reference did not
match this checkpoint (three requests differed for TP4 and two for DP4).
This is evidence for the same-communication offload path, not for numerical
equivalence across MC2/AllToAll or arbitrary production checkpoints. The driver
below keeps the ordinary reference policy; it does not silently apply that
test override. Production checkpoint acceptance and performance measurements
remain separate work.

The single-worker local path and its existing graph hooks remain available.
Global graph execution, speculative decoding, DSpark pools, fault tolerance,
combined TP>1/DP>1 and cross-container/node execution
are rejected. EPLB, elastic EP, SP, biased/fused shared experts and the existing
offload configuration conflicts remain unsupported.

## Runtime order

1. The production weight-creation hook supplies the resolved topology, actual
   EP group rank and model/backbone/layer namespace to each binding.
2. After native loading, workers create a separate Gloo control group with a
   300-second operation timeout. The native EP group is neither changed nor
   destroyed. TP-only execution checks identical TP/EP rank order.
3. Workers agree on layer order, native field layouts, capacity, topology and
   LRC parameters. Different containers/PID namespaces fail before source mapping.
4. Each owner publishes exact prepared native bytes into anonymous memfd regions.
   Descriptors are exchanged over the control group; peers map the regions through
   `/proc/PID/fd/FD`. Only metadata is serialized. Each directory is sealed after
   all owners and fields validate, and the owner releases its private prepared copy.
5. The runner preserves its real local token count before TP padding. Global
   offload keeps DP coordination enabled. Idle, dummy and profile rows contribute
   zero routing history; TP token partitions contribute each real token once.
6. All eager batches select AllToAll before MoE prepare. Resident and owner modes
   share this prepare/finalize algorithm; only the execution weights, physical
   expert count and dispatch object change after routing.
7. Prefill on any active rank and all-dummy/profile forwards use complete owner
   shards. Decode snapshots are gathered in EP rank order and observed once by the
   existing LRC. A global overflow proposal selects owner mode on every rank.
8. Resident loads materialize without publishing a map. Every rank, including idle
   and zero-miss ranks, joins READY after copies finish. Then each local slot map
   and the complete logical-to-physical map are committed.
9. Resident IDs are `rank*S + slot`; owner mode uses global logical IDs and
   `E/P` local rows. Padding route weights are zeroed; resident padding uses a
   valid cached expert. Owner mode preserves valid profile routes to keep the
   dummy workload distributed and clamps invalid padding IDs. Finalize removes
   TP padding.

Source mappings are not pinned tensors. One pinned byte buffer per worker is
bounded by the largest native field of one expert. The correctness path copies
mapped bytes into this staging buffer and waits for each DMA before reusing it.
It preserves NZ padding and packed scales and does not register all shared pages.
This intentionally favors bounded, observable lifetime over transfer throughput.

A failed in-place load may already have overwritten resident bytes. All workers
fail the round without committing a new map; the coordinator becomes unusable
until workers restart. Retrying with the old map is unsafe. Shutdown drains the
pool and device work before releasing mapped views, file descriptors and the
job-owned control group. Anonymous regions disappear when their last reference
is released; there is no shared path cleanup or global service configuration.

## Configuration

Use the existing typed additional config; no new environment variables or runtime
configuration keys are introduced. `num_device_experts` remains slots per worker.
Require `top_k <= P*S < E` and `E % P == 0`, with linear native EP placement and
expert-internal TP=1. Enable `--enforce-eager` and `--enable-expert-parallel`.

```json
{
  "enable_fused_mc2": 0,
  "expert_offload_config": {
    "enabled": true,
    "num_device_experts": 32,
    "host_storage": {"mode": "global_sharded"}
  }
}
```

Set TP>1 with DP=1, or TP=1 with DP>1, using the existing upstream flags. Adjust 32 to the
checkpoint's expert count and top-k. The two shared owner-pool buffers contain
`E/P` experts each and are reused across compatible layers; account for both
buffers and per-layer resident weights in the NPU memory budget.

## Output acceptance

First run the relevant CPU mock suite, including
`tests/ut/distributed/expert_transfer/test_eager_distributed.py`.
The 2/3/4/8-process cases cover both MXFP layouts and topology families, zero-miss rounds,
remote resident churn, unequal real rows, overflow, mixed prefill/decode,
all-dummy input, partial-load failure, map nonpublication and resource release.
The TP round-trip tests cover TP=1/2/3/4/8, including zero, fewer than TP,
exact multiples and nonmultiples greater than TP. Control bootstrap tests also
check actual EP rank order and close only the job-owned Gloo group.

The checkpoint driver accepts a JSON object of `LLM` keyword arguments, including
the actual model path, quantization, TP/DP and model-specific additional config:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python examples/offline_inference/expert_offload_eager_accuracy.py \
  --engine-config /home/l00955465/eager_tp4.json --slots 32 \
  --output /home/l00955465/eager_accuracy_tp4
```

Select exactly TP*DP reserved devices before running; the numbers above are examples.
Run again with a TP1/DP4 engine config and a separate output directory. The driver
follows upstream's process-per-DP-rank bootstrap and uses fresh workers for the
offload-disabled and enabled phases. Seed, prompts, weights, quantization and
topology are identical; greedy token IDs must match. Selected-token logprobs are
also checked, with explicit adjustable `--logprob-atol` and `--logprob-rtol`
(both default to 0.01). These defaults are acceptance settings, not measured
precision claims. This driver does not dump full logits.

Keep `baseline.json`, `offload.json` and `comparison.json`. When a baseline needs
a separate run because of memory limits, use `--phase baseline`, then
`--phase offload --reference /path/to/baseline.json` with otherwise identical
settings. A source-branch or different-topology comparison is a separate
compatibility check and does not replace the same-target/same-topology reference.

If token IDs diverge, locate the first differing step and capture teacher-forced
layer outputs/logits under the same prefix before changing numerical tolerances.
After these cases pass on NPUs, expand batch sizes and resident-capacity
boundaries. Graph replay and optimized transfer backends are later work.
