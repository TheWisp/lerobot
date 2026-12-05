# Recorded rollout: where the safety check would reject

This is an offline reconstruction of rollout `4661a220558140ac9b58f194ecb8f25b`,
“demo with wrist new clean.” The camera footage is the original recorded run.
The overlaid tool positions are computed from its saved targets, calibrated
robot model and joint solutions. No robot was connected or moved for this work.

## First rejection, including the approach

At **6.405 seconds after run start**, the controller requested its first plan,
for demo frame 245. The existing planner solves this first target twice:

1. The first solve supplies the endpoint of the joint-space approach. FK of
   those joint angles misses the requested tool position by **24.706 mm**.
2. The next solve starts from that result and supplies the first demo command.
   Its position error is **7.124 mm**.

Both results are used by the old planner. The new Emergency stop mode checks
step 1 and rejects the whole plan before publishing its approach or demo
commands. The initial reset has already run; cancellation requests a measured
position hold. The physical response to that request is not reconstructed.

![First plan, original RGB and computed tool positions](04-first-rejection.png)

The old run published this plan at 6.414 s and continued moving. The new
planner, called with the saved request, raises:

```text
Frame 245: no acceptable IK solution found (tool error 24.7 mm / 0.1°, limits 10 mm / 10°)
```

**This exposes a default-behavior limitation:** Emergency stop would prevent
this recorded run from starting its first approach, even though the existing
second solve meets the 10 mm threshold. It is evidence that the rejection
works, not that the target is unreachable or that 10 mm is an appropriate
threshold for every task. The first solver call ends after 6 iterations and
the second after 4, below the 50-iteration cap. The solver also penalizes
movement away from its input joint pose; each new call changes that pose.

## Original footage with the rejection time marked

This short excerpt spans the first rejection. The footage continues as it did
in the old run; the banner describes what the new check would decide. It is not
footage of a physical stop.

![Original rollout around the first rejection](06-recorded-rollout.gif)

[Full recorded sequence with the same analysis banners](07-full-recorded-rollout.mp4)

The full sequence covers run time 2.450–18.553 s at 10 playback frames/s.
Each output frame uses the latest recorded camera image at that time. No
future camera image is substituted. The first rejection marker uses the saved
planning-request time, not a measured stopping latency.

## Later ring approach, evaluated separately

The ring plan was requested at **12.803 s**. Its approach endpoint misses by
**137.635 mm**; the second solve misses by **149.309 mm**. Both fail. This is a
separate check of a later recorded plan: with Emergency stop enabled from the
start, the run would already have ended at 6.405 s.

![Later ring plan, original RGB and computed tool positions](05-ring-rejection.png)

## Reconstruction and verification

The source directory is
`~/.config/lerobot/flash/editor/rollouts/rollout-4661a220558140ac9b58f194ecb8f25b`.

- Rebuild `CartesianModel.from_description` from `plan.json`'s
  `robot_cartesian` and `robot_geometry`, without reading today's robot profile.
- Pair each `plan.requested` event with its subsequent `plan.published` event.
  Re-run `plan_demo_range` with the saved keyframe index, starting joints and
  object observations. For revisions 0, 1 and 21, every reconstructed action
  value exactly equals its recorded counterpart (maximum absolute difference
  **0.0**). No target, seed, tolerance or solver setting was changed.
- Re-run those requests with `MotionChecks(mode="stop")`. Each raises at its
  first IK result, before returning a queue. [Results](replay-validation.json)
  include event sequences, times and exact errors.
- Compute FK in robot-base coordinates, then project through the recorded
  `base_from_camera` inverse and camera intrinsics. The two figures use original
  camera frames 119 (6.410 s) and 311 (12.815 s), nearest their planning requests.
  Distances are **3D Euclidean errors in millimetres**, not pixel distances or
  measured physical tool errors.

The older [aggregate table](recorded-checks.txt) only examines queued demo
commands with a `tool_target`. It excludes approach solves and includes unused
replans. It therefore cannot establish the first rejection time. In particular,
its 7.12 mm “world” result is the second solve, not the 24.71 mm approach solve.

The added FK/comparison previously measured 12.5 microseconds per solution
(0.0125 ms), using ten warm passes over the saved commands during other local
work. It is one FK evaluation after existing IK, with no additional IK search;
it is not an end-to-end robot timing measurement.

Source SHA-256 values:

```text
plan.json         bffe4d19cc931d65c96d97c5e9713d93563355b42aea837204a9531af047d780
events.jsonl      160c889e37b91531b3068ef5007f46a845016bebfabbfe2b84560cc6bbce2a4c
camera/index.json 334e6a02ade9d109f36e7843be2f869bd40782a5d7f38a6db4647f515853f883
```
