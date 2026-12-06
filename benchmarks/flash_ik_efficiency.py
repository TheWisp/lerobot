"""Compare fresh planning jobs and complete commands with a frozen Git revision.

Uses only a rollout's recorded geometry and requests; never connects hardware.
Run with PYTHONPATH=src python benchmarks/flash_ik_efficiency.py ROLLOUT --output FILE.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
import types
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pink
import pinocchio as pin

from lerobot.model.pink_kinematics import PinkKinematics
from lerobot.policies.flash.demo_execution import PreparedDemoPlan, plan_demo_range
from lerobot.robots.cartesian_model import CartesianModel

BASE = "6bed48432cd60df335101f1e2cf9dc8d0e7bb0b6"


def load_module(ref, path, name):
    source = subprocess.check_output(["git", "show", f"{ref}:{path}"], text=True)
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, f"{ref}:{path}", "exec"), module.__dict__)
    return module


def pink_model(model):
    pending = [model.kinematics]
    while pending:
        item = pending.pop()
        if isinstance(item, PinkKinematics):
            return item
        pending.extend(v for v in vars(item).values() if hasattr(v, "inverse_kinematics"))
    raise ValueError("Recorded model does not use Pink")


def stats(values):
    return {
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "max_ms": float(max(values)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan_path, events_path = args.rollout / "plan.json", args.rollout / "events.jsonl"
    plan = json.loads(plan_path.read_text())
    requests = [
        event
        for line in events_path.read_text().splitlines()
        if (event := json.loads(line))["kind"] == "plan.requested"
    ]
    old = load_module(
        args.base,
        "src/lerobot/policies/flash/demo_execution.py",
        "lerobot.policies.flash._ik_efficiency_oracle",
    ).plan_demo_range
    old_ik = load_module(args.base, "src/lerobot/model/pink_kinematics.py", "_old_pink_kinematics")
    old_ik.pin, old_ik.pink = pin, pink
    before_model = CartesianModel.from_description(plan["robot_cartesian"], plan["robot_geometry"])
    after_model = CartesianModel.from_description(plan["robot_cartesian"], plan["robot_geometry"])
    inner = pink_model(before_model)
    inner.inverse_kinematics = old_ik.PinkKinematics.inverse_kinematics.__get__(inner)
    start = time.perf_counter()
    prepared = PreparedDemoPlan(plan)
    preparation_ms = (time.perf_counter() - start) * 1000
    variants = {
        "before": (old, plan, before_model),
        "reuse_configuration": (old, plan, after_model),
        "prepare_geometry_and_reuse": (plan_demo_range, prepared, after_model),
    }
    for req in requests[:3]:
        for fn, inputs, model in variants.values():
            fn(inputs, model, req["keyframe"], req["state"], req["observations"], req["time_s"])
    rows = []
    matched = 0
    for req in requests:
        arguments = (req["keyframe"], req["state"], req["observations"], req["time_s"])
        before = old(plan, before_model, *arguments)
        after = plan_demo_range(prepared, after_model, *arguments)
        assert [asdict(a) for a in before.actions] == [asdict(a) for a in after.actions], req["sequence"]
        for field in (
            "target",
            "next_index",
            "evidence",
            "entry_speed_m_s",
            "seed_deg",
            "demo_path_m",
            "demo_duration_s",
            "reference_pose",
            "start_index",
            "entry_ticks",
        ):
            actual, expected = getattr(after, field), getattr(before, field)
            if isinstance(actual, np.ndarray):
                np.testing.assert_array_equal(actual, expected)
            else:
                assert actual == expected, (req["sequence"], field)
        matched += len(after.actions)
        names = list(variants)
        for repetition in range(5):
            order = repetition % len(names)
            for name in names[order:] + names[:order]:
                fn, inputs, model = variants[name]
                start = time.perf_counter()
                result = fn(inputs, model, *arguments, max_actions=6, include_entry=False)
                elapsed = (time.perf_counter() - start) * 1000
                demo = [a for a in before.actions if a.interval.startswith("demo:")][:6]
                assert [a.action for a in result.actions] == [a.action for a in demo]
                rows.append(
                    {
                        "sequence": req["sequence"],
                        "reference": plan["keyframes"][req["keyframe"]]["reference"],
                        "variant": name,
                        "ms": elapsed,
                    }
                )
    report = {
        "base": args.base,
        "rollout": args.rollout.name,
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (plan_path, events_path)
        },
        "preparation_ms": preparation_ms,
        "exact_full_action_matches": matched,
        "summary": {
            role: {
                variant: stats([r["ms"] for r in rows if r["reference"] == role and r["variant"] == variant])
                for variant in variants
            }
            for role in sorted({r["reference"] for r in rows})
        },
        "rows": rows,
        "limits": "Offline fresh six-command jobs; no hardware, SAM or end-to-end FPS measurement.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
