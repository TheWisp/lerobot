"""Opt-in, bounded snapshots of the actual MoSE3 tracking input images."""

import base64
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import cv2


class MoSE3InputDebug:
    def __init__(self, directory, *, record=False):
        self.path = directory / "mose3-inputs.json"
        self.archive = directory / "mose3-inputs" if record else None
        if self.archive is not None:
            self.archive.mkdir(exist_ok=True)
        self.lock = Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mose3-input-debug")
        self.pending = None
        self.generation = 0
        self.request_id = None
        self.expires = 0.0
        self.last_capture = 0.0

    def set_recording_directory(self, directory):
        # Drain the single pending encode before changing its archive destination.
        if self.pending is not None:
            self.pending.result(timeout=10)
        with self.lock:
            self.archive = directory / "mose3-inputs" if directory is not None else None
            if self.archive is not None:
                self.archive.mkdir(exist_ok=True)

    def enable(self, enabled, request_id):
        with self.lock:
            if not enabled and self.request_id != request_id:
                return  # A closing view cannot disable a newer subscription.
            if self.request_id != request_id or not enabled:
                self._clear()
            self.request_id = request_id if enabled else None
            self.expires = time.monotonic() + 8 if enabled else 0.0

    def _clear(self):
        self.generation += 1
        # safe-destruct: one replaceable debug snapshot in this worker's temporary directory.
        self.path.unlink(missing_ok=True)
        self.last_capture = 0.0

    def clear(self):
        with self.lock:
            self._clear()

    def capture(
        self,
        images,
        frame_ids,
        *,
        query_source,
        strategy,
        memory_frame_id,
        retained_frame_ids=None,
        output=None,
        query_groups=(),
    ):
        now = time.monotonic()
        with self.lock:
            if self.archive is not None and self.pending is not None and self.pending.done():
                self.pending.result()  # Surface recording errors in the worker log.
            if (self.archive is None and now >= self.expires) or now - self.last_capture < 0.2:
                return
            if self.pending is not None and not self.pending.done():
                return  # No encoding backlog and no extra GPU readback while busy.
            generation, request_id, expires = self.generation, self.request_id, self.expires
            self.last_capture = now
        import torch
        import torch.nn.functional as functional

        started = time.perf_counter()
        with torch.inference_mode():
            batch = torch.stack(images)
            height, width = batch.shape[-2:]
            factor = min(1.0, 259 / width)
            small = functional.interpolate(
                batch,
                size=(max(1, round(height * factor)), max(1, round(width * factor))),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            pixels = (
                small.mul(255)
                .round()
                .clamp_(0, 255)
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .contiguous()
                .cpu()
                .numpy()
            )
            tracks = self._tracks(output, query_groups, width, height) if output is not None else []
        metadata = {
            "request_id": request_id,
            "frame_id": frame_ids[-1],
            "stage_index": getattr(self, "stage_index", None),
            "frame_ids": list(frame_ids),
            "query_source": query_source,
            "strategy": strategy,
            "memory_frame_id": memory_frame_id,
            "retained_frame_ids": retained_frame_ids
            if retained_frame_ids is not None
            else ([memory_frame_id] if memory_frame_id is not None else []),
            "model_size": [width, height],
            "expires_at": expires,
            "capture_ms": (time.perf_counter() - started) * 1000,
            "tracks": tracks,
        }
        self.pending = self.pool.submit(self._encode, pixels, metadata, generation)

    @staticmethod
    def _tracks(output, groups, width, height):
        """Sample existing dense outputs at fixed initial object queries, on the GPU.

        Called only after the subscription/backlog/rate checks. Includes hidden
        predictions in every input frame; never indexes by the destination pixel.
        One compact readback per object; JSON conversion stays on the encoder.
        """
        import torch
        import torch.nn.functional as functional

        field = torch.cat(
            (output["tracks_pix_norm"][0].float(), output["visibility_logits"][0, ..., None].float()), -1
        ).permute(0, 3, 1, 2)
        tracks = []
        for group in groups:
            query = torch.as_tensor(group["query"], device=field.device, dtype=torch.float32)
            grid = (query / query.new_tensor([width - 1, height - 1]) * 2 - 1)[None, None]
            values = functional.grid_sample(field, grid.expand(len(field), -1, -1, -1), align_corners=True)[
                :, :, 0
            ].transpose(1, 2)
            values[..., :2] = values[..., :2] * ((width**2 + height**2) ** 0.5 / 2)
            values[..., :2] += query.new_tensor([width, height]) / 2 - 0.5
            valid = torch.as_tensor(group.get("valid", True), device=field.device).expand(len(query))
            landmarks = torch.zeros(len(query), device=field.device)
            landmark_ids = torch.as_tensor(group["landmarks"], device=field.device, dtype=torch.long)
            landmarks[landmark_ids] = torch.arange(1, len(landmark_ids) + 1, device=field.device).float()
            flags = torch.cat((torch.stack((valid, landmarks), -1), query), -1)[None].expand(
                len(field), -1, -1
            )
            tracks.append((group["role"], torch.cat((values, flags), -1).cpu().numpy()))
        return tracks

    def _encode(self, pixels, metadata, generation):
        import numpy as np

        started = time.perf_counter()
        tracks = metadata.pop("tracks")
        metadata["query_groups"] = [
            {
                "role": role,
                "point_ids": np.flatnonzero(values[0, :, 3]).tolist(),
                "landmarks": values[0, values[0, :, 3].astype(bool), 4].astype(bool).tolist(),
                "labels": values[0, values[0, :, 3].astype(bool), 4].astype(int).tolist(),
                "query_xy": values[0, values[0, :, 3].astype(bool), 5:7].round(3).tolist(),
                "self_error_px": float(
                    np.median(
                        np.linalg.norm(
                            values[0, values[0, :, 3].astype(bool), :2]
                            - values[0, values[0, :, 3].astype(bool), 5:7],
                            axis=1,
                        )
                    )
                )
                if np.any(values[0, :, 3]) and np.isfinite(values[0, values[0, :, 3].astype(bool), :2]).all()
                else None,
            }
            for role, values in tracks
        ]
        metadata["visibility_logit_threshold"] = 0
        frames = []
        for index, (rgb, frame_id) in enumerate(zip(pixels, metadata["frame_ids"], strict=True)):
            ok, jpeg = cv2.imencode(
                ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 78]
            )
            if not ok:
                return
            role = (
                "Reference"
                if index == 0
                else "Current"
                if index == len(pixels) - 1
                else "Retained"
                if frame_id in metadata["retained_frame_ids"]
                else "Recent"
            )
            frames.append(
                {
                    "frame_id": frame_id,
                    "role": role,
                    "image": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
                    "tracks": [
                        [
                            [round(float(v), 3) if np.isfinite(v) else None for v in point]
                            for point in values[index, values[0, :, 3].astype(bool), :3]
                        ]
                        for _, values in tracks
                    ],
                }
            )
        metadata.update(images=frames, encode_ms=(time.perf_counter() - started) * 1000)
        data = json.dumps(metadata)
        if self.archive is not None:
            # Persist the exact sampled output, not a later re-inference. The
            # single-slot encoder bounds work; skipped calls remain explicit.
            path = self.archive / f"{metadata['frame_id']:010d}.json.gz"
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(gzip.compress(data.encode(), compresslevel=1))
            temporary.replace(path)
        with self.lock:
            if generation != self.generation or time.monotonic() >= self.expires:
                return
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(data)
            temporary.replace(self.path)

    def close(self):
        with self.lock:
            self.expires = 0.0
            self._clear()
        self.pool.shutdown(wait=True, cancel_futures=self.archive is None)
        if self.archive is not None and self.pending is not None:
            self.pending.result()
