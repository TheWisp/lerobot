# Bounded FLASH action queue

Measured on 2026-12-06 against `706b2570918eee1b6f41af40487d3dde40df7a85`.
The saved input is `rollout-4661a220558140ac9b58f194ecb8f25b`
(“demo with wrist new clean”); its gamepad is `object_1` and its ring is
`object_2`. Input hashes and individual measurements are in [planning.json](planning.json).

The live queue defaults to at most six commands, including the approach move.
Demo editor Settings → Execution saves a different integer limit of two or more.
The measurements below use the default of six.
At 30 Hz that is 200 ms of commands. When three or fewer remain, the existing
planning thread resumes a lazy action iterator. The iterator keeps the previous
IK solution as its seed. It does not repeat the approach or redo completed IK.
A changed object pose still starts a new plan with the existing exact-change
trigger and solver settings. During a long approach, that job only solves the
endpoint needed to update the approach; later demo targets wait until needed.

```mermaid
flowchart LR
    A[Recorded Cartesian targets] --> B[Planning thread]
    B --> C[At most six joint commands]
    C --> D[30 Hz motor loop]
    D -->|Three or fewer commands left| B
    E[Changed object pose] -->|Replace unsent commands| B
```

## Fresh plans when every observation changes

The exact pose comparison can request another plan on every noisy observation
before the grasp reference is frozen. The work limit must hold without reusing
any continuation. With a queue size of six, a fresh job performs at most seven
IK solves: the existing initial-target solve plus up to six demo commands.
Only one planning job can be in flight.

The benchmark also starts a fresh six-command demo calculation on every saved
request, ignoring the cheaper approach-only job size. No continuation is reused.
It uses the same recorded targets and seeds and verifies the resulting joint
commands against the original planner. These are separate offline jobs, not a
new live rollout or a claim about the frequency of replanning.

| Recorded object | Original full-range job, median | Fresh six-command job, median | Fresh job p95 | Largest fresh job observed |
| --------------- | ------------------------------: | ----------------------------: | ------------: | -------------------------: |
| Gamepad         |                        16.64 ms |                       1.45 ms |       1.71 ms |                    1.84 ms |
| Ring            |                       342.55 ms |                      15.71 ms |      21.67 ms |                   22.07 ms |

The ring's approach-only update is cheaper than this full allowance. The table
below retains the original request mix for comparison; its initial/update median
must not be used as a worst-case figure.

The bound applies to the number of IK calls, not elapsed time. Solver difficulty
and scheduling still affect duration. Fixed demo transforms and range boundaries
are prepared once; path metadata still sums the remaining precomputed distances. The maximum above is observed on these inputs, not a universal bound.
No pose deadband or update suppression was added. Solver weights, convergence
threshold and iteration budget are unchanged.

## Measured planning work

The benchmark replays all 32 original requests, using the saved robot geometry,
joint units, measured starting joints and object observations. It loads the
original full planner and IK loop directly from the base commit. Live planning
uses the same prepared geometry path as the worker; preparation took 11.82 ms
once at run startup and is excluded from per-job timings. Each variant is timed three
times after warm-up, rotating their order. The initial/update job size follows
the recorded approach progress. Refills are measured separately by finishing each fixed plan
in chunks of three commands.

| Recorded object | Requests | Original full-range job, median | Bounded initial/update job, median | Refill containing IK, median / p95 |
| --------------- | -------: | ------------------------------: | ---------------------------------: | ---------------------------------: |
| Gamepad         |       20 |                        16.64 ms |                            0.81 ms |                     0.45 / 0.51 ms |
| Ring            |       11 |                       342.55 ms |                            4.41 ms |                     6.28 / 9.15 ms |

The remaining request is the initial world-referenced range: 1.04 ms becomes
0.41 ms, with a later 0.27 ms refill. The ring jobs remain more expensive because
the unchanged solver needs many more iterations for those recorded targets.

These numbers describe smaller planning jobs and removal of redundant setup
within each job, not end-to-end frame rate. A completed fixed trajectory still requires the same IK
calls; the change defers that work and avoids doing it for distant commands
before a plan is replaced. Initial/update jobs across these recorded inputs use
101 IK calls instead of 2,646; that total deliberately excludes the new refills
and is not a whole-run savings claim. Real execution may request new plans at
different times because planning now finishes sooner.

Environment: AMD Ryzen 9 9950X, Python 3.12.13, NumPy 2.2.6, Pink 4.2.0,
Pinocchio 4.0.0, proxsuite 0.7.3 and qpsolvers 4.12.0. Tests were finished before
timing; this was a desktop measurement without CPU affinity or frequency locking.

## Removing repeated computation within a job

The queue-only revision was `6bed48432cd60df335101f1e2cf9dc8d0e7bb0b6`.
It still copied Pinocchio data and computed kinematics twice after each IK
correction, and converted and validated every remaining stored tool pose on
each observation. The current code updates the same configuration once after
clamping, prepares the fixed demo geometry once, and places only requested
command targets at the new observed pose. The final target is also placed for
status reporting. Live observations are still validated on every replan.

The separate paired experiment in [ik-efficiency.json](ik-efficiency.json) uses
five rotating repetitions of each fresh six-command job:

| Recorded section           | Queue only | Reuse IK configuration | Also prepare fixed geometry |
| -------------------------- | ---------: | ---------------------: | --------------------------: |
| Gamepad, median            |    4.53 ms |                4.26 ms |                     1.45 ms |
| Ring, median               |   24.38 ms |               19.50 ms |                    15.62 ms |
| Ring, largest observed job |   32.93 ms |               27.30 ms |                    22.89 ms |

Preparation took 10.35 ms once at startup in this experiment. Every complete
action and planning metadata field matched the queue-only baseline. The primary
table above is a separate comparison against the actual main-branch planner and
IK implementation, including completion across queue refills.

Plans missing `demo_tool` retain their reference-based path-length calculation;
mixed old/new entries are supported. This fallback still places the remaining
poses for path metadata. The normal stored-demo path only sums precomputed
distances. There is no cache of changing observations. Preparation owns a copy
of the plan and rejects malformed future geometry before execution starts.

## Smaller iteration budgets and damping: experiment only

`benchmarks/flash_ik_damping.py` tries budgets of five and ten steps with Pink
FrameTask LM damping of 0, 0.001, 0.01, 0.1 and 1. It uses the saved requests and
307 independently known-reachable targets: FK of recorded joint states within
their limits, with adjacent recorded seeds and larger 5/30/90-degree seed
perturbations. A failed solver is not used as proof of unreachability.
[The summary and worst reachable regressions](ik-damping-summary.json) include
the source hashes, target, witness joints and both solutions. The reproducible
script writes the full per-case results, which are omitted here to avoid a
multi-megabyte generated file.

| Solver variant                 | Ring fresh job, median | Largest adjacent joint change within these batches | Largest extra position miss on known-reachable targets |
| ------------------------------ | ---------------------: | -------------------------------------------------: | -----------------------------------------------------: |
| Original, 50 steps             |               23.97 ms |                                              49.9° |                                               baseline |
| Configuration reuse, 50 steps  |               19.18 ms |                                              49.9° |                                                   0 mm |
| Reuse, 10 steps, no LM damping |                8.63 ms |                                              63.5° |                                                0.49 mm |
| Reuse, 10 steps, LM 0.1        |                7.78 ms |                                               4.8° |                                               143.8 mm |

These timings deliberately retain the old geometry preparation, isolating the
solver experiment. Joint differences describe computed batches, not measured
physical motion or a safety bound. Lower budgets can stop at different points
in an oscillation; damping that smooths these difficult targets can substantially
worsen acquisition of a reachable target from a distant starting posture.
Consequently production retains its existing budget, weights and damping.

An additional synthetic stress case (target translated by one metre, seed near
a joint limit) also showed that even repeated runs of the original 50-step loop
can produce joint answers differing by over 200 degrees. A trace first differed
at about 1e-14 in a QP correction, then diverged over later iterations. Exact
final-output assertions are therefore not meaningful for that unstable case.
The committed test instead records its real solver corrections and verifies
identical joints, tool transforms and Jacobians at every update when replaying
those same corrections through the new integration path. Convergent real-QP
cases and the saved rollout still compare final outputs exactly. This change
does not fix the existing solver stability/acceptance problem described in
[#299](https://github.com/TheWisp/lerobot/issues/299).

## Correctness and failure cases

For every recorded request, the benchmark fully consumes the lazy plan and
compares every field of every action against the base commit. All **4,463
actions match exactly**, including joint values, gripper commands, tool targets,
ordering and final-range markers. This proves equivalence for fixed inputs; it
does not claim identical closed-loop trajectories under different scheduling.

[test_bounded_demo_queue.py](../../../tests/policies/flash/test_bounded_demo_queue.py)
uses real robot IK, the real action queue and the real motor loop. It covers:

- Chunk boundaries in degree and normalized joint units, with no repeated IK.
- A different object pose on every motor tick, with no grasp freeze: every fresh
  planning job stays within capacity plus one IK call and every demo frame is sent.
  The test reaches the full work allowance at capacities two, six and nine.
- A long approach followed by demo commands, with a bound on the entire queue.
- A refill arriving after the queue drains: hold the last goal, then send every
  remaining command once, including gripper changes.
- Motor deadline slips while a refill is pending: append after the deferred
  commands rather than overwriting them.
- Object updates completing during or after the approach, preserving the number
  of approach commands still to send and every demo frame.
- A gripper change while a new reference is being solved: discard the late
  reference and continue the committed one, including through occlusion.
- Multiple ranges: only the final demo command completes a range; a later
  object range still waits for its reference.
- Cancellation with a pending refill, and separate mutable models for status FK
  and planning IK.
- The actual planning thread completing a simulation with multiple queue fills.
- An IK exception in a later refill: fail the run without publishing the partially
  computed chunk or continuing motor dispatch.

The GUI execution tests also save and reload the queue setting, reject invalid
values without changing the saved setup, lock the input during a run, and
follow the serialized launch configuration into the actual worker for the
default, minimum and an odd queue size. The queue tests exercise those sizes
through approach and demo dispatch.

![Default action queue setting](01-queue-setting.png)

Captured from the actual Demo editor Settings dialog using a throwaway empty
GUI configuration. No hardware was selected or opened.

The existing execution, queue, rollout recording/trajectory and GUI execution
API tests also pass. Updates to `test_demo_execution.py` pass the new planning
arguments through its spies, feed manually dispatched receipts through the same
progress callback, and check the full remaining approach rather than assuming
every approach command is already materialized in the queue.

[mutations.json](mutations.json) records five deliberate regressions, each caught
by its named test: removing the bound, overwriting the retained prefix, shortening
the approach to the queued portion, accepting a reference after a gripper change,
and sharing mutable FK data with IK. The original code was restored after each
experiment and the tests were rerun on the restored implementation.

[efficiency-mutations.json](efficiency-mutations.json) additionally records the
tests rejecting per-iteration configuration reconstruction, double kinematics
updates, and repeated preparation on noisy live observations. The restored
implementation passes these tests. Prepared-plan tests compare old path-length
and range-boundary rules, cover missing/mixed stored tool poses, and verify that
later edits to the caller's plan cannot change the prepared input.

The shared Pink, SO-101/SO-107 trajectory, calibrated kinematics, Cartesian IK
and execution checks pass. The optional OpenArm MuJoCo/Mink installation check
is skipped because its dependency is unavailable; the Pink OpenArm tests run.
This is targeted validation, not the full repository suite or a hardware run.

## Reproduction and limits

From the checkout, using an interpreter with the FLASH dependencies:

```bash
PYTHONPATH=src python benchmarks/flash_bounded_queue.py /path/to/rollout-4661a220558140ac9b58f194ecb8f25b --output planning.json
PYTHONPATH=src python benchmarks/flash_ik_efficiency.py /path/to/rollout-4661a220558140ac9b58f194ecb8f25b --output ik-efficiency.json
PYTHONPATH=src python benchmarks/flash_ik_damping.py /path/to/rollout-4661a220558140ac9b58f194ecb8f25b --output ik-damping.json
PYTHONPATH=src:. python -m pytest tests/policies/flash/test_bounded_demo_queue.py tests/policies/flash/test_demo_execution.py tests/policies/flash/test_flash_core.py tests/policies/flash/test_rollout_recording.py tests/policies/flash/test_rollout_trajectory.py tests/gui/test_flash_editor_execution.py -q
```

No robot was connected or moved. SAM, depth processing, real motor bus latency
and live closed-loop tracking were not benchmarked. Six commands is a starting
lookahead, not a demonstrated optimum or a hard real-time guarantee. If a job
outlasts the queued commands, the motor loop keeps reading and retains the last
commanded goal until more commands arrive. This change does not add reachability,
collision or motion-limit enforcement; the paused safety work is separate.
An error in a future IK solve is now discovered when its chunk is filled, after
earlier commands may have executed. The executor still fails the run on that
error, but lazy IK no longer evaluates the entire range before starting motion.
