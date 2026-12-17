"""A shared, scale-preserving image region for one live RGB-D demo run."""

import cv2
import numpy as np

PATCH = 14
MODEL_LONG_EDGE = 518


class ImageGrid:
    """One camera-pixel distance per model pixel, centred on both images."""

    def __init__(self, camera_size, long_edge=MODEL_LONG_EDGE, *, size=None):
        self.camera_size = tuple(camera_size)
        self.size = size or tuple(
            max(1, round(n * long_edge / max(camera_size) / PATCH)) * PATCH for n in camera_size
        )
        self.pitch = min(n / m for n, m in zip(camera_size, self.size, strict=True))
        self.origin = (np.asarray(camera_size) - np.asarray(self.size) * self.pitch) / 2

    def to_camera(self, xy):
        origin = xy.new_tensor(self.origin) if hasattr(xy, "new_tensor") else self.origin
        return (xy + 0.5) * self.pitch + origin - 0.5

    def to_model(self, xy):
        origin = xy.new_tensor(self.origin) if hasattr(xy, "new_tensor") else self.origin
        return (xy + 0.5 - origin) / self.pitch - 0.5

    def camera_bounds(self, region):
        """Convert model pixel edges (x, y, right, bottom) to camera pixel edges."""
        return np.asarray(region) * self.pitch + np.tile(self.origin, 2)

    def contains(self, query):
        """Only query points with a full interpolation footprint on the image."""
        return ((query >= 0) & (query <= query.new_tensor(self.size) - 1)).all(-1)

    def sample(self, rgb):
        """Sample a fractional centre crop on device. Average subpixels when downsampling."""
        import torch
        import torch.nn.functional as functional

        if rgb.shape[-2:] != self.camera_size[::-1]:
            raise ValueError("RGB dimensions changed after choosing the MoSE3 image grid")
        if rgb.shape[-2:] == self.size[::-1]:
            return rgb
        # A centred box filter suppresses aliasing before reducing resolution.
        # Narrow it symmetrically at a border instead of repeating edge pixels.
        samples = max(1, round(self.pitch))
        taps = torch.arange(samples, device=rgb.device) * 2 - (samples - 1)
        axes = []
        for n, m in zip(self.camera_size, self.size, strict=True):
            centres = (torch.arange(m, device=rgb.device) * 2 + 1 - m) * self.pitch
            radius = (n - 1 - centres.abs()).clamp_min(0)
            offsets = taps.clamp(-radius[:, None], radius[:, None])
            axes.append(((centres[:, None] + offsets) / n).flatten())
        y, x = torch.meshgrid(axes[1], axes[0], indexing="ij")
        grid = torch.stack((x, y), -1)
        image = functional.grid_sample(rgb[None], grid[None], padding_mode="border", align_corners=False)
        return functional.avg_pool2d(image, samples)[0] if samples > 1 else image[0]


def grow_region(previous, masks, grid=None):
    """Keep all initial query images and recent frames on the same patch grid.

    Grow monotonically to include new object locations. Losing a mask must
    never shrink the search area or change the original query coordinates.
    """
    bounds = []
    for mask in masks:
        grid = grid or ImageGrid(mask.shape[::-1])
        if mask.shape[::-1] != grid.camera_size:
            raise ValueError("Shared masks must use the same camera grid")
        x, y, w, h = cv2.boundingRect(np.asarray(mask, dtype=np.uint8))
        if w and h:
            edges = np.array([[x, y], [x + w, y + h]])
            bounds.append(np.clip((edges - grid.origin) / grid.pitch, 0, grid.size))
    if not bounds:
        return previous
    lo, hi = np.min(bounds, axis=0)[0], np.max(bounds, axis=0)[1]
    full = np.asarray(grid.size)
    margin = 2 * PATCH
    if previous is None:
        size = PATCH * np.ceil((hi - lo + 2 * margin) / PATCH)
        size = np.minimum(full, np.maximum((full // PATCH * 2 // 3) * PATCH, size))
        a = np.clip(PATCH * np.rint((lo + hi - size) / (2 * PATCH)), 0, full - size)
        b = a + size
    else:
        a, b = np.reshape(previous, (2, 2))
    a = np.where(lo - a < margin, np.maximum(0, PATCH * np.floor((lo - 2 * margin) / PATCH)), a)
    b = np.where(b - hi < margin, np.minimum(full, PATCH * np.ceil((hi + 2 * margin) / PATCH)), b)
    return tuple(map(int, (*a, *b)))


class LiveWindow:
    """One cache per tracker. Only the independent image encoder can be reused."""

    def __init__(self):
        self.grid = None
        self.bounds = None
        self.region = None
        self.features = {}
        self.hits = 0

    def update(self, masks, *, crop=True):
        masks = tuple(masks)
        if not masks:
            return
        if self.grid is None:
            self.grid = ImageGrid(masks[0].shape[::-1])
        # Stereo can use the object bounds even when MoSE3 sees the full view.
        self.bounds = grow_region(self.bounds, masks, self.grid)
        region = self.bounds if crop else None
        if region == self.region:
            return
        if region is not None:
            x, y, right, bottom = region
            if not (0 <= x < right <= self.grid.size[0] and 0 <= y < bottom <= self.grid.size[1]) or any(
                edge % PATCH for edge in region
            ):
                raise ValueError("MoSE3 crop must fit the full image on the 14-pixel patch grid")
        self.features.clear()
        self.region = region

    def crop(self, images):
        if self.grid is None or any(im.shape[-2:] != self.grid.size[::-1] for im in images):
            raise ValueError("All MoSE3 inputs must use the full image grid before cropping")
        x, y, right, bottom = self.region
        return [im[..., y:bottom, x:right] for im in images]

    def predict(self, model, ids, batch):
        import torch

        # The pinned model calls base.encoder once on normalized images, then
        # reads only patch tokens. The decoder always sees every frame in order.
        encoder = model.base.encoder
        missing = [i for i, fid in enumerate(ids) if fid not in self.features]
        if not missing:
            # Repeated requests normally hit the shared prediction directly.
            # Keep a valid encoder batch even for a fully cached sub-window.
            missing = [len(ids) - 1]
        if len(missing) == 1 and len(ids) > 1:
            # Preserve the tested two-image encoder batch for the current pair.
            missing = sorted({*missing, len(ids) - 2, len(ids) - 1})
        self.hits = len(ids) - len(missing)

        def select(module, inputs):
            (images,) = inputs
            if len(images) != len(ids):
                raise ValueError("MoSE3 encoder needs one image per capture ID")
            return (torch.stack([images[i] for i in missing]),)

        def merge(module, inputs, result):
            encoded = result["x_norm_patchtokens"]
            for i, tokens in zip(missing, encoded, strict=True):
                self.features[ids[i]] = tokens.clone()
            self.features = {fid: self.features[fid] for fid in ids}
            return {"x_norm_patchtokens": torch.stack(list(self.features.values()))}

        # Hooks are scoped to one synchronous call on the camera worker's model.
        with encoder.register_forward_pre_hook(select), encoder.register_forward_hook(merge):
            return model(batch, query_frame_idx=0)
