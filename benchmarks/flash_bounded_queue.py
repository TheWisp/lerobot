"""Replay recorded planning requests without hardware or current calibration.

Example:
    PYTHONPATH=src python benchmarks/flash_bounded_queue.py ROLLOUT --output results.json

The oracle is the complete planner from the specified Git base. Compare every
action across chunk boundaries, then time the jobs the live executor requests:
initial chunks, changed-target chunks, and continuations. This does not measure
SAM, camera processing, motor I/O or end-to-end control latency.
"""

import argparse
import hashlib
import json
import platform
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pink
import pinocchio as pin
from flash_ik_efficiency import load_module, pink_model

from lerobot.policies.flash.demo_execution import PreparedDemoPlan, plan_demo_range
from lerobot.robots.cartesian_model import CartesianModel

BASE = "706b2570918eee1b6f41af40487d3dde40df7a85"


def baseline(ref):
    return load_module(
        ref, "src/lerobot/policies/flash/demo_execution.py", "lerobot.policies.flash._bounded_queue_oracle"
    ).plan_demo_range


def requests_with_entry_progress(events):
    active_range = None
    entry_left = 0
    for event in events:
        if event["kind"] == "plan.requested":
            yield event, active_range, entry_left
        elif event["kind"] == "plan.published":
            active_range = event["keyframe"]
            entry_left = sum(a["interval"].startswith("entry:") for a in event["actions"])
        elif event["kind"] == "control.tick":
            receipt = event["tick"].get("receipt")
            if receipt and receipt["requested"]["interval"].startswith("entry:"):
                entry_left -= 1


def measure(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter() - start) * 1000


def summary(values):
    return {
        "samples": len(values),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "max_ms": float(max(values)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--capacity", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.capacity < 2 or args.repeats < 1:
        parser.error("capacity must be at least two and repeats must be positive")
    plan_path = args.rollout / "plan.json"
    events_path = args.rollout / "events.jsonl"
    plan = json.loads(plan_path.read_text())
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    requests = list(requests_with_entry_progress(events))
    old = baseline(args.base)
    old_ik = load_module(args.base, "src/lerobot/model/pink_kinematics.py", "_bounded_queue_old_pink")
    old_ik.pin, old_ik.pink = pin, pink
    old_model = CartesianModel.from_description(plan["robot_cartesian"], plan["robot_geometry"])
    inner = pink_model(old_model)
    inner.inverse_kinematics = old_ik.PinkKinematics.inverse_kinematics.__get__(inner)
    model = CartesianModel.from_description(plan["robot_cartesian"], plan["robot_geometry"])
    prepared, preparation_ms = measure(PreparedDemoPlan, plan)
    calls = 0

    def counted(inverse):
        def counted_inverse(*a, **kw):
            nonlocal calls
            calls += 1
            return inverse(*a, **kw)

        return counted_inverse

    model.inverse = counted(model.inverse)
    old_model.inverse = counted(old_model.inverse)
    # Warm native imports and the QP solver before paired timing.
    for req, _, _ in requests[:3]:
        old(plan, old_model, req["keyframe"], req["state"], req["observations"], req["time_s"])
        plan_demo_range(prepared, model, req["keyframe"], req["state"], req["observations"], req["time_s"])
    rows = []
    matched_actions = 0
    for req, previous_index, entry_left in requests:
        index = req["keyframe"]
        key = plan["keyframes"][index]
        replacement = (
            previous_index is not None
            and plan["keyframes"][previous_index]["reference_frame"] == key["reference_frame"]
        )
        inputs = (prepared, model, index, req["state"], req["observations"], req["time_s"])
        old_inputs = (plan, old_model, *inputs[2:])
        expected = old(*old_inputs)
        chunk = plan_demo_range(*inputs, max_actions=args.capacity)
        actual = list(chunk.actions)
        refill_times = []
        refill_ik_times = []
        while not actual[-1].interval_complete:
            calls = 0
            chunk, elapsed = measure(chunk.take, args.capacity // 2)
            refill_times.append(elapsed)
            if calls:
                refill_ik_times.append(elapsed)
            actual.extend(chunk.actions)
        assert [asdict(a) for a in actual] == [asdict(a) for a in expected.actions], req["sequence"]
        matched_actions += len(actual)
        before_ms, after_ms, fresh_window_ms = [], [], []
        limit = 1 if replacement and entry_left >= args.capacity else args.capacity
        for repetition in range(args.repeats):
            # Rotate order to reduce bias from CPU frequency and warm caches.
            variants = ("before", "after", "fresh_window")
            offset = repetition % len(variants)
            variants = variants[offset:] + variants[:offset]
            for variant in variants:
                calls = 0
                if variant == "before":
                    full, elapsed = measure(old, *old_inputs)
                    before_calls = calls
                    before_ms.append(elapsed)
                elif variant == "after":
                    part, elapsed = measure(
                        plan_demo_range, *inputs, max_actions=limit, include_entry=not replacement
                    )
                    after_calls = calls
                    after_ms.append(elapsed)
                else:
                    # Stress the full work allowance on every recorded input,
                    # without the cheaper approach-only job or any continuation.
                    fresh, elapsed = measure(
                        plan_demo_range, *inputs, max_actions=args.capacity, include_entry=False
                    )
                    fresh_calls = calls
                    assert calls <= args.capacity + 1
                    fresh_window_ms.append(elapsed)
        comparable = (
            [a for a in full.actions if a.interval.startswith("demo:")] if replacement else full.actions
        )
        assert [a.action for a in part.actions] == [a.action for a in comparable[: len(part.actions)]]
        demo_actions = [a for a in full.actions if a.interval.startswith("demo:")]
        assert [a.action for a in fresh.actions] == [a.action for a in demo_actions[: args.capacity]]
        rows.append(
            {
                "request_sequence": req["sequence"],
                "reference": key["reference"],
                "keyframe": index,
                "replacement": replacement,
                "entry_commands_left": entry_left,
                "full_actions": len(expected.actions),
                "chunk_actions": len(part.actions),
                "before_ik_calls": before_calls,
                "after_ik_calls": after_calls,
                "before_ms": before_ms,
                "after_ms": after_ms,
                "fresh_window_ms": fresh_window_ms,
                "fresh_window_ik_calls": fresh_calls,
                "refill_ms": refill_times,
                "refill_with_ik_ms": refill_ik_times,
            }
        )
    groups = defaultdict(list)
    for row in rows:
        groups[row["reference"]].append(row)
    report = {
        "base": args.base,
        "python": platform.python_version(),
        "capacity": args.capacity,
        "repeats": args.repeats,
        "preparation_ms": preparation_ms,
        "rollout": args.rollout.name,
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (plan_path, events_path)
        },
        "requests": len(rows),
        "exact_action_matches": matched_actions,
        "summary": {
            reference: {
                "requests": len(group),
                "before_ik_calls": sum(r["before_ik_calls"] for r in group),
                "after_ik_calls": sum(r["after_ik_calls"] for r in group),
                "before": summary([v for r in group for v in r["before_ms"]]),
                "after": summary([v for r in group for v in r["after_ms"]]),
                "fresh_window": summary([v for r in group for v in r["fresh_window_ms"]]),
                "max_fresh_window_ik_calls": max(r["fresh_window_ik_calls"] for r in group),
                "refill_with_ik": summary([v for r in group for v in r["refill_with_ik_ms"]])
                if any(r["refill_with_ik_ms"] for r in group)
                else None,
            }
            for reference, group in groups.items()
        },
        "rows": rows,
        "limits": "Offline planning only; no SAM, camera, motor I/O or closed-loop performance claim. "
        "Job totals replay the original requests, not a new run's scheduling. Refills are reported separately.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
