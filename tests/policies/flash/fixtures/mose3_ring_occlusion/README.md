# Ring covered by a phone, 2026-12-11

This is the user's demo-editor live reproduction. Full-frame RGB tracking used
MoSE3 revision `5280ca2ea4c8cf41ac174645fd3aada430af7f40`, a four-image window,
RGB-D assistance disabled, and latest-visible retention enabled. The ring moves
before a phone covers it; dimming the phone's screen accompanies false visibility
and replacement of the retained reference.

`frames.mkv` contains 110 **lossless RGB images** at the original 848×480 resolution.
The container's four-fps time base is only storage order. Replay uses the capture
IDs and source timestamps in `manifest.json`; it never crops or interpolates the
images. Each decoded image and the video have SHA-256 integrity checks.

The first image is initial live reference 16, with the original 512 transferred
query coordinates, valid flags and displayed landmark identities. The remaining
images are saved processed captures 2820–3694. The original recorder dropped 221
camera captures, including 3173. Missing images are **not substituted**. The
reproduction therefore starts with a reduced warm-up and does not claim exact
replay of the original live window schedule. All compared strategies get the
same available-frame schedule.

Visibility intervals were inspected in the raw images, independently of model
predictions. Ambiguous hand/contact intervals are excluded. Labels concern the
whole ring being visible or covered; they do not specify hidden positions or
precise material-point correspondence. The clip ends covered, so it does not
contain natural recovery. An optional, explicitly synthetic reveal probe appends
earlier clear images to check that an always-rejecting rule cannot pass.

`checkpoints.npz` contains nine original RGB images for fast CPU tests.
`predictions.npz` contains real checkpoint outputs at eight of those frames,
recomputed using the baseline replay's exact input IDs. These are recorded model
outputs, not hand-written or mocked predictions. `manifest.json` separately keeps
the original live diagnostics, whose input schedule differs from the reduced
replay.

Run the hardware-free checks:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src \
  python -m pytest tests/policies/flash/test_mose3_ring_occlusion.py -q
```

Run the actual model regression with the cached weights and CUDA:

```sh
LEROBOT_TEST_MOSE3_GPU=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  PYTHONPATH=src python -m pytest tests/policies/flash/test_mose3_ring_occlusion.py -q
```

The visibility-only model test is a **strict expected failure**, because the live
implementation is still affected. The appearance candidate is research code,
not an editor change. Its passing test is not a claim that MoSE3's predictions
while covered are correct.

Compare all candidates and retain detailed model inputs, outputs and decisions:

```sh
PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python tests/policies/flash/mose3_retention_replay.py \
  --output /tmp/mose3-retention-comparison --reveal-probe
```
