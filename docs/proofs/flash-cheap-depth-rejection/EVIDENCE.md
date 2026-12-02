# Cheap depth rejection with unchanged results

FLASH can construct a complete graph of contradictory depth samples even when
several separated samples already prove that the candidate must be rejected.
This change adds a sufficient rejection check over at most 64 already eligible
projected points. It retains the original full check whenever that sample is
inconclusive.

The production change is independent of the earlier scoring-cache and group
vectorization work. Its base is `main` at
`826111ae5af2a4d295f2441490008bf08342b6cb`.

## Why the shortcut preserves the rule

Let the original neighborhood radius be `r`, and the configured minimum number
of independent supports be `k`. If the sample contains `k` points pairwise
farther than `2r` apart, either they lie in at least `k` graph components, or
some component contains two of those points and has a bounding-box diagonal
larger than `2r`. Both cases already reject under the full rule. A sample that
fails to prove this says nothing about acceptance and uses the full graph.

The radius still comes from all eligible contradicted points. Depth evidence,
occlusion handling, thresholds, diagnostic fields and pose ranking are
unchanged. The comparison uses a conservative next-representable bound above
`2r`. Distances use float64, matching the original component bounds. Only the
sample is converted (at most 64 points); float64 input needs no extra copy.
This matters at the boundary: computing a float32 norm can round above `2r`
when the original float64 extent remains below it. No tracking-result version
change is needed.

## Exact results and regression checks

A fresh standalone capture through `LiveSurfaceSession` was compared with the
archived source of the base commit. All 51 FLASH Python source files in that
archive were checked against current `origin/main` before using it. The
single-native-thread comparison covers every saved row, match, surface,
reference, accepted-frame ID and map version; only explicitly listed elapsed
time fields and benchmark work counters are excluded.

```text
Exactly equal frames: {'clip': 475, 'cube': 4, 'pointer': 3, 'ring': 4}
```

The replay uses the saved one-object airplane clip
`saved-1711711bc1c0496f9fbd46df60217c49` and the checked-in
`motion_recovery_20261117` fixture. The clip's existing tracking loss remains
unchanged. This is an equivalence check, not an accuracy or recovery claim.

`test_cheap_surface_rejection.py` compares the shortcut with the original
full-graph rule. Its oracle uses float64 component extents, as the original
implementation does. Coverage includes:

- A public `check_pose` regression: with float32 points and a noninteger
  tolerance, a connected component has extent `4.482860289...` pixels, below
  the `4.482860427...` limit. A float32 norm rounds to `4.482860565...`, causing
  a false rejection without the conversion. The original and fixed checks
  permit this pose; a slightly stricter tolerance still rejects it.
- Float32 and float64 inputs just below, on and above extent boundaries,
  including reordered and duplicated points; depths, densities and minimum
  support counts on both sides of the 64-point sample limit.
- Connected and disconnected rejecting regions, compact permitted regions,
  omitted bridging points and contradictions entirely missed by sampling.
- A depth distribution whose sample suggests the wrong neighborhood radius;
  the full eligible distribution must continue to set it.
- Empty evidence, partial contradictions, nonfinite projections, points
  behind the camera, zero depth and out-of-image projections.

The public float32 regression failed with the reviewed implementation and
passes after conversion. Restoring float32 arithmetic in memory reproduces
that failure. Changing separation from `2r` to `r` makes the omitted-bridge
case fail. Disabling the shortcut makes both graph-skipping tests fail.

A separate deterministic differential run extracted `_coherent_protrusion`
directly from the base commit and compared it with the final implementation:
12,264 combinations of nonempty subsets of a 3-by-3 pixel grid, neighborhood
radii and support counts, plus 10,000 randomized diagonal boundary cases.
Both float32 and float64 were exercised, with shuffled and duplicated points.
There were no mismatches: 8,795 permitted and 13,469 rejected cases.

The existing scene-depth, retained-view boundary-depth and surface-depth
validity tests pass unchanged alongside the new guardrails. The focused
pytest run reports `78 passed`, with two pre-existing SWIG deprecation
warnings. It includes the existing saved live-controller regression; the
new shortcut-specific cases are synthetic. The repository-wide pytest suite
was not run, consistent with the task's targeted-test constraint.

These finite checks support the rejection argument above; they do not prove
all possible recordings. Sampling can miss an early-rejection opportunity,
which costs time but cannot change the verdict because the full check runs.
This change does not improve the underlying depth evidence or its thresholds.

## Direct timing against main

Measured on 2026-12-02 on an AMD Ryzen 9 9950X, using three alternating
main/branch pairs over the full 475-frame recording. Whole-step latency
below is the median of the three per-run medians, in milliseconds.
Observed and lost frames are reported separately. SAM, Foundation Stereo,
camera capture, display and history writing are excluded.

| Frame type        |     Main | This change |
| ----------------- | -------: | ----------: |
| Observed tracking | 74.90 ms |    73.41 ms |
| Lost              | 71.53 ms |    66.92 ms |

Lost-frame time decreases by 4.60 ms (6.4%); the observed-frame medians remain
close and do not establish a normal-tracking speedup.

Scoring/checking mean self time, averaged equally across the three runs,
changes from 40.79 to 37.26 ms on lost frames and
from 18.49 to 18.33 ms on observed frames.

| Run      | Observed frames | Observed median ms | Lost frames | Lost median ms | Predicted |
| -------- | --------------: | -----------------: | ----------: | -------------: | --------: |
| main 1   |             160 |              74.90 |         313 |          71.53 |         1 |
| branch 1 |             160 |              73.20 |         313 |          66.92 |         1 |
| main 2   |             160 |              75.25 |         313 |          71.58 |         1 |
| branch 2 |             153 |              73.41 |         321 |          66.09 |         0 |
| main 3   |             153 |              73.41 |         321 |          68.65 |         0 |
| branch 3 |             160 |              73.96 |         313 |          67.18 |         1 |

Every run also has one initialized frame. With two native GICP threads,
the existing solver can vary between runs; the frame counts above expose
that variation. Exact-result validation uses one native thread separately.
These timings describe this single-object recording, not multi-object
scaling or full perception-pipeline frame rate.

The runner waited for three quiet CPU samples before each attempt
(at least 95% idle and at most 0.8 external CPU cores). It discarded
attempts with more than two external cores in one sample or more than
one external core in two consecutive samples. The six retained runs
passed that predeclared exclusion policy; eight contended attempts were
discarded. Source hashes still matched after all six retained runs.

## Reproduction and source provenance

Measurements use the supplied `frame_breakdown_fine.py` harness with
`LiveSurfaceSession`, recorded masks and recorded depth. It instruments stage
self time and separately measures whole-step wall time. The equality harness
is `flash_pose_scoring.py capture` followed by `compare`, with native GICP
threads set to one in both captures. Timing uses the saved production setting
of two threads. Each broad replay runs in a user systemd scope with a 24 GiB
memory limit and no swap.

The focused test command, from the repository root in the FLASH environment,
is:

```sh
PYTHONPATH=src:. python -m pytest -q \
  tests/policies/flash/test_cheap_surface_rejection.py \
  tests/policies/flash/test_scene_depth_constraints.py \
  tests/policies/flash/test_retained_view_boundary_depth.py \
  tests/policies/flash/test_surface_depth_validity.py
```

The local artifact directory is
`/home/feit/.cache/flash-tracker-restart/pose-scoring-20261201/`:

- `cheap-rejection-final-timing/` contains the six retained timing captures,
  summary, CPU samples, run log and SHA-256 source manifest.
- `cheap-rejection-fix-validation/equality-final.pkl` and `equality.log` contain
  the final exact comparison against `equality-main.pkl`.
- `cheap-rejection-fix-validation/` also retains `tests.log`, `before-fix.log`,
  `mutation-*.log`, `quality.log`, `provenance.json` and the differential script
  and result log. The boundary generator uses seed 85419; the base method is
  extracted directly from Git without rewriting its calculation.

Only `surface_grounding.py` differs between the measured production trees.
Its SHA-256 fingerprints are:

```text
main:   a8573635dae5d6b357acbd6e59cfaeb5192bb00619b062d34190e08748bdcdad
branch: 76480b8d36aaf8c017d15ad334208b0971aab76b2919834d1202eac4a0f3d4ca
```
