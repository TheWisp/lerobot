"""Causal real-model replay of the recorded phone-over-ring failure.

Research candidates only: this does not change editor settings or live tracking.
The captured initial queries bypass only demo-to-live initialization; image resize,
model invocation, output sampling, and temporal selection use production code.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lerobot.policies.flash.mose3_context import MoSE3Context
from lerobot.policies.flash.mose3_demo_session import MoSE3DemoSession
from lerobot.policies.flash.mose3_prediction import sample
from lerobot.policies.flash.mose3_session import MODEL_REVISION, SOURCE_REVISION, load_model
from lerobot.policies.flash.mose3_window import ImageGrid

MODEL_SIZE = (518, 294)  # Recorded fixture grid, before uniform scaling.


def recorded_query(manifest, device):
    grid = ImageGrid(manifest["original_size_wh"])
    xy = np.array(manifest["initial_queries"]["model_query_xy"])
    camera = (xy + 0.5) * np.array(grid.camera_size) / MODEL_SIZE - 0.5
    return torch.as_tensor(grid.to_model(camera), device=device, dtype=torch.float32)


ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests/policies/flash/fixtures/mose3_ring_occlusion"
STRATEGIES = (
    "visible4",
    "visible8",
    "threshold3",
    "appearance",
    "appearance_balanced",
    "balanced_requery",
    "cycle",
    "pinned_control",
)


def load_fixture(directory=FIXTURE):
    import av

    manifest = json.loads((directory / "manifest.json").read_text())
    video = directory / "frames.mkv"
    assert hashlib.sha256(video.read_bytes()).hexdigest() == manifest["video_sha256"]
    with av.open(str(video)) as stream:
        decoded = [frame.to_ndarray(format="rgb24") for frame in stream.decode(video=0)]
    assert len(decoded) == len(manifest["frames"])
    images = {}
    for row, rgb in zip(manifest["frames"], decoded, strict=True):
        assert hashlib.sha256(rgb.tobytes()).hexdigest() == row["sha256_rgb"]
        images[row["frame"]] = rgb
    return manifest, images


def descriptors(image, xy, *, balance=False):
    """Small RGB patches, pooled to chromaticity; no CPU intermediate or depth."""
    offsets = xy.new_tensor([[x, y] for y in (-2, 0, 2) for x in (-2, 0, 2)])
    rgb = sample(image.permute(1, 2, 0), (xy[:, None] + offsets).flatten(0, 1))
    rgb = rgb.reshape(-1, len(offsets), 3).mean(1)
    if balance:
        # Gray-world compensation for global exposure/white-balance changes.
        # This is a research assumption, not invariance to arbitrary lighting.
        rgb = rgb / image.mean(dim=(1, 2)).clamp_min(0.05)
    return rgb / rgb.sum(1, keepdim=True).clamp_min(0.1)


def appearance_score(reference, image, xy, valid, *, tolerance=0.10, balance=False):
    """Fraction of mapped object support whose RGB chromaticity is preserved."""
    delta = torch.linalg.vector_norm(descriptors(image, xy, balance=balance) - reference, dim=1)
    finite = torch.isfinite(xy).all(1)
    inside = (xy >= 0).all(1) & (xy < xy.new_tensor(MODEL_SIZE)).all(1)
    return ((delta < tolerance) & finite & inside & valid).float().sum() / valid.sum().clamp_min(1)


def visibility_gate(xy, logits, landmarks, valid, *, threshold=1.0):
    good = (
        torch.isfinite(xy).all(1)
        & torch.isfinite(logits)
        & (logits > threshold)
        & (xy >= 0).all(1)
        & (xy < xy.new_tensor(MODEL_SIZE)).all(1)
    )
    mapped = valid[landmarks]
    return (good[landmarks] | ~mapped).all() & mapped.any()


def label(manifest, frame):
    for value in ("visible", "occluded"):
        if any(lo <= frame <= hi for lo, hi in manifest["labels"][value + "_ranges"]):
            return value
    return "unknown"


def metrics(manifest, rows):
    visible = [r for r in rows if label(manifest, r["frame"]) == "visible"]
    covered = [r for r in rows if label(manifest, r["frame"]) == "occluded"]
    promoted = [r["frame"] for r in covered if r["decision"]["accepted"]]
    times = [r["wall_ms"] for r in rows[8:]]
    gate_times = [r["gate_gpu_ms"] for r in rows[8:]]
    return {
        "visible_frames": len(visible),
        "visible_frames_accepted": sum(r["decision"]["accepted"] for r in visible),
        "covered_frames": len(covered),
        "covered_frames_accepted": len(promoted),
        "first_covered_frame_accepted": promoted[0] if promoted else None,
        "covered_landmarks_reported_visible_fraction": float(
            np.mean(
                [
                    np.asarray(r["visibility_logits"])[
                        np.asarray(manifest["initial_queries"]["valid"])[
                            manifest["initial_queries"]["landmark_indices"]
                        ]
                    ]
                    > 0
                    for r in covered
                ]
            )
        ),
        "last_memory_frame": rows[-1]["decision"]["after_frame_id"],
        "median_wall_ms": float(np.median(times)),
        "p95_wall_ms": float(np.percentile(times, 95)),
        "median_gate_gpu_ms": float(np.median(gate_times)),
        "note": "Whole-object visibility labels; no hidden-position or natural recovery ground truth.",
    }


@torch.inference_mode()
def run(model, manifest, rgbs, strategy, *, reveal_probe=False):
    predictor = SimpleNamespace(model=model, device=next(model.parameters()).device)
    device = predictor.device
    query = recorded_query(manifest, device)
    valid = torch.tensor(manifest["initial_queries"]["valid"], device=device)
    landmarks = torch.tensor(manifest["initial_queries"]["landmark_indices"], device=device)
    context = MoSE3Context(8 if strategy == "visible8" else 4, "visible_memory")
    images = {
        fid: MoSE3DemoSession.full_image(
            predictor, torch.tensor(rgb, device=device).permute(2, 0, 1).float() / 255
        )
        for fid, rgb in rgbs.items()
    }
    reference = manifest["initial_reference_frame"]
    balance = strategy in ("appearance_balanced", "balanced_requery")
    appearance = descriptors(images[reference], query, balance=balance)
    query_reference = reference
    current_query = query
    schedule = [r["frame"] for r in manifest["frames"] if r["frame"] != reference]
    probe_ids = []
    if reveal_probe:
        # Explicit synthetic cut to earlier REAL clear images. Never scored as
        # natural recovery; tests that a gate which never updates cannot pass.
        for offset, original in enumerate((3138, 3146, 3163, 3138, 3146, 3163), 1):
            fid = schedule[-1] + offset if not probe_ids else probe_ids[0] + offset - 1
            images[fid] = images[original]
            probe_ids.append(fid)
        schedule.extend(probe_ids)
    rows = []
    for step, fid in enumerate(schedule):
        context.append(fid, images[fid])
        selected = context.inputs()
        ids = [reference, *(i for i, _ in selected)]
        assert ids == sorted(set(ids)) and ids[-1] == fid
        assert len(ids) <= context.window_images
        torch.cuda.synchronize()
        started = time.perf_counter()
        query_index = ids.index(query_reference)
        if strategy == "balanced_requery":
            # Same production output sampling, but ask MoSE3 to query the retained
            # visible image. This explores 2D identity propagation only; native
            # poses would need composition before this could enter the live path.
            predictor.model = lambda batch, query_frame_idx=0, source_index=query_index: model(
                batch, query_frame_idx=source_index
            )
        xy, logits = MoSE3DemoSession.predict(
            predictor, [images[reference], *(im for _, im in selected)], current_query
        )
        gate_start, gate_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        gate_start.record()
        good = visibility_gate(
            xy, logits, landmarks, valid, threshold=3.0 if strategy == "threshold3" else 1.0
        )
        score = appearance_score(appearance, images[fid], xy, valid, balance=balance)
        cycle_error = query.new_tensor(float("nan"))
        if strategy in ("appearance", "appearance_balanced", "balanced_requery"):
            good &= score >= 0.60
        elif strategy == "cycle":
            back_xy, back_logits = MoSE3DemoSession.predict(
                predictor, [images[fid], images[reference]], xy.nan_to_num()
            )
            error = torch.linalg.vector_norm(back_xy - query, dim=1)
            cycle_error = error[landmarks][valid[landmarks]].max()
            back_good = visibility_gate(back_xy, back_logits, landmarks, valid)
            good &= back_good & (cycle_error < 3.0)
        elif strategy == "pinned_control":
            # Manually chosen clear image, an oracle control, not a deployable gate.
            good &= fid <= 3163
        gate_end.record()
        values = (
            torch.cat(
                (
                    xy[landmarks].flatten(),
                    logits[landmarks],
                    good.float()[None],
                    score[None],
                    cycle_error[None],
                )
            )
            .cpu()
            .numpy()
        )
        wall_ms = (time.perf_counter() - started) * 1000
        decision = context.observe(bool(values[-3]))
        if strategy == "balanced_requery" and decision["accepted"]:
            current_query = xy.clone()
            query_reference = fid
        count = len(landmarks)
        rows.append(
            {
                "frame": fid,
                "input_frame_ids": ids,
                "decision": decision,
                "query_frame_id": ids[query_index],
                "xy": ImageGrid(manifest["original_size_wh"])
                .to_camera(values[: count * 2].reshape(-1, 2))
                .tolist(),
                "visibility_logits": values[count * 2 : count * 3].tolist(),
                "appearance_fraction": float(values[-2]),
                "cycle_max_error_model_px": float(values[-1]) if np.isfinite(values[-1]) else None,
                "wall_ms": wall_ms,
                "gate_gpu_ms": gate_start.elapsed_time(gate_end),
                "synthetic_reveal_probe": fid in probe_ids,
            }
        )
        if step % 25 == 0:
            print(strategy, step, "/", len(schedule), "memory", decision["after_frame_id"], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=STRATEGIES)
    parser.add_argument("--reveal-probe", action="store_true")
    parser.add_argument(
        "--export-samples-from",
        type=Path,
        help="Baseline replay JSON to freeze real predictions for CPU regression tests",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    manifest, rgbs = load_fixture()
    assert manifest["model_revision"] == MODEL_REVISION
    assert manifest["source_revision"] == SOURCE_REVISION
    model = load_model(lambda msg: print(msg, flush=True))
    results = {}
    for strategy in args.strategies:
        rows = run(model, manifest, rgbs, strategy, reveal_probe=args.reveal_probe)
        (args.output / f"{strategy}.json").write_text(json.dumps(rows, indent=2) + "\n")
        actual = [r for r in rows if not r["synthetic_reveal_probe"]]
        results[strategy] = metrics(manifest, actual)
        probes = [r for r in rows if r["synthetic_reveal_probe"]]
        if probes:
            results[strategy]["synthetic_reveal_accepted"] = sum(r["decision"]["accepted"] for r in probes)
        (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
        print(strategy, json.dumps(results[strategy]), flush=True)
    if args.export_samples_from:
        export_samples(model, manifest, rgbs, args.export_samples_from)


@torch.inference_mode()
def export_samples(model, manifest, rgbs, source):
    """Freeze actual model outputs, never fabricated point correspondences."""
    with np.load(FIXTURE / "checkpoints.npz") as data:
        selected = set(data["frame_ids"].tolist()) - {manifest["initial_reference_frame"]}
    predictor = SimpleNamespace(model=model, device=next(model.parameters()).device)
    query = recorded_query(manifest, predictor.device)
    images = {
        fid: MoSE3DemoSession.full_image(
            predictor, torch.tensor(rgb, device=predictor.device).permute(2, 0, 1).float() / 255
        )
        for fid, rgb in rgbs.items()
    }
    samples = []
    for row in json.loads(source.read_text()):
        if row["frame"] not in selected:
            continue
        xy, logits = MoSE3DemoSession.predict(predictor, [images[i] for i in row["input_frame_ids"]], query)
        samples.append((row["frame"], xy.cpu().numpy(), logits.cpu().numpy(), row["input_frame_ids"]))
    np.savez_compressed(
        FIXTURE / "predictions.npz",
        frame_ids=np.array([r[0] for r in samples]),
        xy_model=np.stack([r[1] for r in samples]),
        logits=np.stack([r[2] for r in samples]),
        input_ids=np.array([r[3] for r in samples]),
    )
    print("Exported", len(samples), "real-model prediction checkpoints", flush=True)


if __name__ == "__main__":
    main()
