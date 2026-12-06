"""Offline damping/budget experiment; does not change production defaults.

Use saved robot geometry and compare reachable targets with known joint-space
witnesses. Report pose residuals and joint changes, not just timing. The planner
is frozen at the queue-only baseline so geometry preparation does not confound
this solver experiment. No hardware is accessed.
"""

import argparse
import hashlib
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import pink
import pinocchio as pin
from flash_ik_efficiency import BASE, load_module, pink_model
from scipy.spatial.transform import Rotation

from lerobot.model.pink_kinematics import PinkKinematics
from lerobot.robots.cartesian_model import CartesianModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rollout = args.rollout
    plan_demo_range = load_module(
        BASE,
        "src/lerobot/policies/flash/demo_execution.py",
        "lerobot.policies.flash._damping_planner",
    ).plan_demo_range
    plan = json.loads((rollout / "plan.json").read_text())
    requests = [
        json.loads(line)
        for line in (rollout / "events.jsonl").read_text().splitlines()
        if json.loads(line)["kind"] == "plan.requested"
    ]
    model = CartesianModel.from_description(plan["robot_cartesian"], plan["robot_geometry"])
    pk = pink_model(model)
    old_module = load_module(BASE, "src/lerobot/model/pink_kinematics.py", "_damping_old_pink")
    old_module.pin, old_module.pink = pin, pink
    old = old_module.PinkKinematics.inverse_kinematics
    reuse = PinkKinematics.inverse_kinematics
    frame_task = pk._FrameTask
    variants = [("current", 50, 0.0, old), ("reuse_only", 50, 0.0, reuse)]
    variants += [
        (f"lm{damping:g}_n{cap}", cap, damping, reuse)
        for damping in (0.0, 0.001, 0.01, 0.1, 1.0)
        for cap in (5, 10)
    ]

    def set_variant(variant):
        _, pk.max_iters, damping, fn = variant
        pk.inverse_kinematics = fn.__get__(pk)
        pk._FrameTask = partial(frame_task, lm_damping=damping)

    def error(actual, target):
        return {
            "mm": float(np.linalg.norm(actual[:3, 3] - target[:3, 3]) * 1000),
            "deg": float(Rotation.from_matrix(actual[:3, :3].T @ target[:3, :3]).magnitude() * 180 / np.pi),
        }

    def run(req):
        return plan_demo_range(
            plan,
            model,
            req["keyframe"],
            req["state"],
            req["observations"],
            req["time_s"],
            max_actions=6,
            include_entry=False,
        )

    for req in requests[:3]:
        run(req)
    rows = []
    for rep in range(3):
        for req in requests:
            for variant in variants[rep:] + variants[:rep]:
                set_variant(variant)
                start = time.perf_counter()
                result = run(req)
                ms = (time.perf_counter() - start) * 1000
                actions = [a.action for a in result.actions]
                q = np.array([[a[n] for n in model.joint_names] for a in actions]) / model.units_per_degree
                rows.append(
                    {
                        "repeat": rep,
                        "sequence": req["sequence"],
                        "reference": plan["keyframes"][req["keyframe"]]["reference"],
                        "variant": variant[0],
                        "ms": ms,
                        "errors": [
                            error(model.forward(a.action), np.asarray(a.tool_target)) for a in result.actions
                        ],
                        "joint_step_max_deg": float(np.max(np.abs(np.diff(q, axis=0))))
                        if len(q) > 1
                        else 0.0,
                        "actions": actions,
                    }
                )

    # Each target below has a known reachable witness q, independent of any solver.
    # Recorded adjacent joint states cover the original unwarped demo, including
    # its wrist-limit region. Larger joint perturbations test acquisition moves.
    cases = []
    for i, key in enumerate(plan["keyframes"]):
        if i and key["frame"] != plan["keyframes"][i - 1]["frame"] + 1:
            continue
        seed = plan["keyframes"][max(0, i - 1)]["state"]
        witness = key["state"]
        if all(
            lo <= witness[n] / u <= hi
            for n, u, lo, hi in zip(
                model.joint_names, model.units_per_degree, model.lower_deg, model.upper_deg, strict=True
            )
        ):
            cases.append(
                {
                    "kind": "recorded_adjacent",
                    "seed": seed,
                    "witness": witness,
                    "target": model.forward(witness),
                }
            )
    rng = np.random.default_rng(20261206)
    for size in (5, 30, 90):
        for _ in range(40):
            key = plan["keyframes"][int(rng.integers(len(plan["keyframes"])))]
            witness = key["state"]
            q = np.array([witness[n] for n in model.joint_names]) / model.units_per_degree
            q = np.clip(
                q + rng.uniform(-size, size, len(q)),
                np.array(model.lower_deg) + 0.01,
                np.array(model.upper_deg) - 0.01,
            )
            seed = dict(zip(model.joint_names, q * model.units_per_degree, strict=True)) | {
                model.gripper: witness[model.gripper]
            }
            cases.append(
                {
                    "kind": f"reachable_seed_offset_{size}deg",
                    "seed": seed,
                    "witness": witness,
                    "target": model.forward(witness),
                }
            )

    for case in cases:
        witness_deg = model.degrees(case["witness"])
        assert np.all(witness_deg >= model.lower_deg) and np.all(witness_deg <= model.upper_deg)

    reach = []
    for i, case in enumerate(cases):
        for variant in variants:
            set_variant(variant)
            start = time.perf_counter()
            action = model.inverse(case["seed"], case["target"])
            ms = (time.perf_counter() - start) * 1000
            reach.append(
                dict(
                    case=i,
                    kind=case["kind"],
                    variant=variant[0],
                    ms=ms,
                    iterations=pk.last_n_iters,
                    **error(model.forward(action), case["target"]),
                    action=action,
                )
            )

    set_variant(variants[0])
    summary = {}
    for variant in variants:
        name = variant[0]
        summary[name] = {}
        for role in ("object_1", "object_2"):
            subset = [r for r in rows if r["variant"] == name and r["reference"] == role]
            errs = [e for r in subset for e in r["errors"]]
            summary[name][role] = {
                "ms": float(np.median([r["ms"] for r in subset])),
                "mm_median": float(np.median([e["mm"] for e in errs])),
                "mm_max": max(e["mm"] for e in errs),
                "deg_max": max(e["deg"] for e in errs),
                "joint_step_max_deg": max(r["joint_step_max_deg"] for r in subset),
            }
        for kind in sorted({r["kind"] for r in reach}):
            subset = [r for r in reach if r["variant"] == name and r["kind"] == kind]
            old_rows = {r["case"]: r for r in reach if r["variant"] == "current" and r["kind"] == kind}
            summary[name][kind] = {
                "mm_median": float(np.median([r["mm"] for r in subset])),
                "mm_max": max(r["mm"] for r in subset),
                "deg_max": max(r["deg"] for r in subset),
                "worse_by_1mm": sum(r["mm"] > old_rows[r["case"]]["mm"] + 1 for r in subset),
                "worse_by_1deg": sum(r["deg"] > old_rows[r["case"]]["deg"] + 1 for r in subset),
                "max_extra_mm": max(r["mm"] - old_rows[r["case"]]["mm"] for r in subset),
            }
    report = {
        "base": BASE,
        "rollout": rollout.name,
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (rollout / "plan.json", rollout / "events.jsonl")
        },
        "summary": summary,
        "planning": rows,
        "reachable": reach,
        "cases": [{**c, "target": c["target"].tolist()} for c in cases],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
