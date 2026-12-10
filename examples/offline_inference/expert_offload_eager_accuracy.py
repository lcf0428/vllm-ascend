# SPDX-License-Identifier: Apache-2.0
"""Compare eager greedy token IDs and selected-token logprobs on reserved NPUs.

Use an engine-kwargs JSON file and explicitly selected devices for TP or DP. Each phase
uses fresh processes, following vLLM's offline DP launch protocol. This script
does not change the parent environment or any server/container configuration.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import signal
import socket
import time
from pathlib import Path


def compare_results(reference, actual, *, atol, rtol):
    if len(reference) != len(actual) or not reference:
        raise AssertionError("reference and offload must cover the same nonempty request set")
    max_error = 0.0
    for expected, result in zip(reference, actual):
        if (expected["index"], expected["prompt_token_ids"]) != (result["index"], result["prompt_token_ids"]):
            raise AssertionError("request order or tokenized prompts differ")
        tokens = expected["token_ids"]
        if not tokens or tokens != result["token_ids"]:
            raise AssertionError(f"greedy token IDs differ for request {expected['index']}")
        left, right = expected["selected_logprobs"], result["selected_logprobs"]
        if len(left) != len(tokens) or len(right) != len(tokens):
            raise AssertionError("every generated token must have a selected-token logprob")
        for position, (a, b) in enumerate(zip(left, right)):
            if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a, b, abs_tol=atol, rel_tol=rtol):
                raise AssertionError(f"logprob differs at request {expected['index']}, token {position}: {a} vs {b}")
            max_error = max(max_error, abs(a - b))
    return {
        "requests": len(reference),
        "tokens": sum(len(row["token_ids"]) for row in reference),
        "max_selected_logprob_abs_error": max_error,
        "token_ids_equal": True
    }


def _worker(rank, dp_size, port, engine, prompts, max_tokens, destination):
    os.setsid()
    # Existing upstream bootstrap variables are scoped to this child process.
    os.environ.update({
        "VLLM_DP_RANK": str(rank),
        "VLLM_DP_RANK_LOCAL": str(rank),
        "VLLM_DP_SIZE": str(dp_size),
        "VLLM_DP_MASTER_IP": "127.0.0.1",
        "VLLM_DP_MASTER_PORT": str(port),
    })
    from vllm import LLM, SamplingParams

    indexed = [(index, prompt) for index, prompt in enumerate(prompts) if index % dp_size == rank]
    if not indexed:
        indexed = [(-1, "Placeholder")]
    params = [
        SamplingParams(temperature=0, seed=0, max_tokens=max_tokens + max(index, 0) % 3, logprobs=1)
        for index, _ in indexed
    ]
    llm = LLM(**engine)
    try:
        outputs = llm.generate([prompt for _, prompt in indexed], params, use_tqdm=False)
        if len(outputs) != len(indexed):
            raise RuntimeError("generation omitted a submitted request")
        records = []
        for (index, _), output in zip(indexed, outputs):
            if index < 0:
                continue
            generated = output.outputs[0]
            records.append({
                "index": index,
                "prompt_token_ids": list(output.prompt_token_ids),
                "token_ids": list(generated.token_ids),
                "text": generated.text,
                "selected_logprobs": [
                    float(values[token].logprob) for token, values in zip(generated.token_ids, generated.logprobs)
                ],
            })
        Path(destination).write_text(json.dumps(records, ensure_ascii=False, indent=2))
    finally:
        llm.llm_engine.engine_core.shutdown()


def run_phase(engine, dp_size, prompts, args, phase):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    context = mp.get_context("spawn")
    paths = [args.output / f'{phase}-dp{rank}.json' for rank in range(dp_size)]
    children = [
        context.Process(target=_worker, args=(rank, dp_size, port, engine, prompts, args.max_tokens, str(paths[rank])))
        for rank in range(dp_size)
    ]
    try:
        for child in children:
            child.start()
        deadline = time.monotonic() + args.timeout
        while any(child.is_alive() for child in children):
            if any(child.exitcode not in (None, 0) for child in children):
                raise RuntimeError(f'{phase} worker failed; inspect its traceback')
            if time.monotonic() >= deadline:
                raise TimeoutError(f'{phase} exceeded {args.timeout} seconds')
            for child in children:
                child.join(timeout=0.1)
        if any(child.exitcode != 0 for child in children):
            raise RuntimeError(f'{phase} worker failed')
    finally:
        for child in children:
            if child.is_alive():
                # Only a process group created by this invocation may be stopped.
                if os.getpgid(child.pid) == child.pid:
                    os.killpg(child.pid, signal.SIGTERM)
                else:
                    child.terminate()
                child.join(timeout=5)
    records = sorted([row for path in paths for row in json.loads(path.read_text())], key=lambda row: row["index"])
    if [row["index"] for row in records] != list(range(len(prompts))):
        raise RuntimeError("generation must return every prompt exactly once")
    (args.output / f'{phase}.json').write_text(json.dumps(records, ensure_ascii=False, indent=2))
    return records


def validate_topology(tp_size, dp_size, visible_devices):
    if any(type(value) is not int or value < 1 for value in (tp_size, dp_size)):
        raise ValueError("TP and DP must be positive integers")
    if not ((tp_size > 1 and dp_size == 1) or (tp_size == 1 and dp_size > 1)):
        raise ValueError("use TP>1 with DP=1 or TP=1 with DP>1")
    devices = [item.strip() for item in visible_devices.split(",")]
    if any(not item.isdecimal() for item in devices):
        raise ValueError("set ASCEND_RT_VISIBLE_DEVICES to reserved numeric device IDs")
    if len({int(item) for item in devices}) != len(devices):
        raise ValueError("ASCEND_RT_VISIBLE_DEVICES must contain distinct device IDs")
    if len(devices) != tp_size * dp_size:
        raise ValueError("ASCEND_RT_VISIBLE_DEVICES must contain TP * DP reserved device IDs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-config", type=Path, required=True, help="JSON of LLM keyword arguments")
    parser.add_argument("--slots", type=int, required=True, help="resident slots per EP worker")
    parser.add_argument("--prompts", type=Path, help="JSON array of prompt strings or tokenized prompt objects")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=["both", "baseline", "offload"], default="both")
    parser.add_argument("--reference", type=Path, help="baseline.json when only the offload phase is run")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--logprob-atol", type=float, default=0.01)
    parser.add_argument("--logprob-rtol", type=float, default=0.01)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.max_tokens < 1 or args.timeout < 1 or args.logprob_atol < 0 or args.logprob_rtol < 0:
        parser.error("token/time limits must be positive and numerical tolerances nonnegative")
    engine = json.loads(args.engine_config.read_text())
    dp_size = engine.pop("data_parallel_size", 1)
    tp_size = engine.get("tensor_parallel_size", 1)
    try:
        validate_topology(tp_size, dp_size, os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""))
    except ValueError as exc:
        parser.error(str(exc))
    if args.slots < 1:
        parser.error("--slots must be positive")
    if engine.get("speculative_config"):
        parser.error("eager distributed offload does not yet support speculative decoding")
    if args.phase == "offload" and args.reference is None:
        parser.error("--phase offload requires --reference baseline.json")
    engine.update(enforce_eager=True, enable_expert_parallel=True, seed=0)
    additional = engine.setdefault("additional_config", {})
    additional["enable_fused_mc2"] = 0
    additional.pop("expert_offload_config", None)
    prompts = json.loads(args.prompts.read_text()) if args.prompts else [
        "What is 2 + 2?",
        "Write a short greeting.",
        "Explain why the sky looks blue in one sentence.",
    ]
    if not isinstance(prompts, list) or not prompts:
        parser.error("--prompts must contain a nonempty JSON array")
    args.output.mkdir(parents=True, exist_ok=True)
    reference = json.loads(args.reference.read_text()) if args.reference else None
    if args.phase in ("both", "baseline"):
        reference = run_phase(engine, dp_size, prompts, args, "baseline")
    if args.phase in ("both", "offload"):
        offload = copy.deepcopy(engine)
        offload["additional_config"]["expert_offload_config"] = {
            "enabled": True,
            "num_device_experts": args.slots,
            "host_storage": {
                "mode": "global_sharded"
            },
        }
        actual = run_phase(offload, dp_size, prompts, args, "offload")
        report = compare_results(reference, actual, atol=args.logprob_atol, rtol=args.logprob_rtol)
        (args.output / "comparison.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
