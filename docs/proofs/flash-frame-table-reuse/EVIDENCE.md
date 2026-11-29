# Each camera frame's fit tables, built once

Captured on `0ac4a2c85` (main) and the branch that reuses the tables, replaying
`tests/policies/flash/fixtures/motion_recovery_20261117` with policy
`checked_fit` and GICP on one thread. Every build of
`PreparedTargetSurface` (distance-to-mask image, nearest-depth image, point
index, fit sample, mask outline), every growth view re-derived from an
observation, and every re-index of a step's own measured points was recorded
per step and attributed to the frame it was built from.

![what one tracked step builds, main vs the branch](reuse-steps.png)

1. **Inputs.** Frame 2747 of the `cube` case and the accepted observation,
   frame 2741.
2. **main.** Six builds on this step. Frame 2741's tables are rebuilt for the
   retained-view fit and again for the geometry check, frame 2747's points are
   indexed twice more, and surface growth re-derives frame 2747's distance and
   nearest-depth images.
3. **Branch.** One build: frame 2747's tables. The rest read tables already
   built.
4. **Every frame of the fixture.** On main a frame's tables are built up to
   five times (frame 4750 stayed the accepted observation for two steps). On
   the branch each frame's tables are built once. A case's first frame also
   makes its growth images before any fit, on both.

Replay rows from both trees are identical, so the picture shows less work, not
different results.

## Where the whole tracker step's time goes

![whole tracker step by stage, main vs the branch](frame-breakdown.png)

A saved 475-frame live clip (`saved-1711711b`, not in the repository) replayed
through `LiveSurfaceSession` with its recorded masks and production settings,
three times per tree, alternating main and the branch on an otherwise idle
host. Each stage's functions were wrapped with timers, and each call counted
only its own time, not that of wrapped calls inside it, so the stages add up
to the whole step. Mean ms per frame over the three runs:

| Stage                                  | main | branch |
| -------------------------------------- | ---: | -----: |
| scoring poses + geometry checks        | 33.0 |   31.9 |
| scene groups                           | 10.7 |   10.7 |
| **building lookup tables**             | 10.5 |    4.6 |
| image matching                         |  6.1 |    6.1 |
| local surface fitting (GICP)           |  4.5 |    4.3 |
| object points + image motion           |  3.9 |    3.9 |
| Python garbage collection, main thread |  3.3 |    4.8 |
| other object-step work                 |  3.3 |    3.2 |
| surface growth + refresh               |  2.0 |    1.9 |
| uncertainty + Kalman pose update       |  1.7 |    1.6 |
| other tracker work                     |  1.1 |    1.1 |
| depth filtering                        |  0.5 |    0.5 |
| **whole tracker step**                 | 80.6 |   74.6 |

Building lookup tables is 10.5–10.6 ms in every main run and 4.6 ms in every
branch run. Every other row stays within its run-to-run spread except two that
trade time: a full garbage collection takes about 170 ms over this process's
~580,000 tracked objects, and both trees run the same number of them (27 and
26 over a replay process, from `gc.get_stats()`). Where one fires differs. The
timer counts collections on the main thread only; one on a search worker
thread appears as the main thread waiting inside pose scoring. Together the
two rows differ by 0.4 ms.

Without the timers, the same replays measured a whole-step median of
76.3–77.9 ms on main and 70.6–71.8 ms on the branch, and a `group_growing_ms`
median of 53.7–55.1 ms and 48.2–49.9 ms.
