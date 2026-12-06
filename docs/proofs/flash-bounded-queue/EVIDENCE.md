# Bounded FLASH action queue

Measured on 2026-12-06 against `d64c6728375f1e9abd0edb83da58a28eb6351c7f`.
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
| Gamepad         |                        16.68 ms |                       4.58 ms |       4.90 ms |                    5.28 ms |
| Ring            |                       336.66 ms |                      24.14 ms |      31.97 ms |                   32.40 ms |

The ring's approach-only update is cheaper than this full allowance. The table
below retains the original request mix for comparison; its initial/update median
must not be used as a worst-case figure.

The bound applies to the number of IK calls, not elapsed time. Solver difficulty
and scheduling still affect duration; range setup still scans the remaining
keyframes. The maximum above is observed on these inputs, not a universal bound.
No pose deadband, update suppression, solver change or caching was added.

## Measured planning work

The benchmark replays all 32 original requests, using the saved robot geometry,
joint units, measured starting joints and object observations. It loads the
original full planner directly from the base commit. Each variant is timed three
times after warm-up, rotating their order. The initial/update job size follows
the recorded approach progress. Refills are measured separately by finishing each fixed plan
in chunks of three commands.

| Recorded object | Requests | Original full-range job, median | Bounded initial/update job, median | Refill containing IK, median / p95 |
| --------------- | -------: | ------------------------------: | ---------------------------------: | ---------------------------------: |
| Gamepad         |       20 |                        16.68 ms |                            3.73 ms |                     0.51 / 0.58 ms |
| Ring            |       11 |                       336.66 ms |                            9.62 ms |                    8.08 / 11.78 ms |

The remaining request is the initial world-referenced range: 1.03 ms becomes
0.58 ms, with a later 0.35 ms refill. The ring jobs remain more expensive because
the unchanged solver needs many more iterations for those recorded targets.

These numbers describe **smaller planning jobs**, not faster full-range IK or
end-to-end frame rate. A completed fixed trajectory still requires the same IK
calls; the change defers that work and avoids doing it for distant commands
before a plan is replaced. Initial/update jobs across these recorded inputs use
101 IK calls instead of 2,646; that total deliberately excludes the new refills
and is not a whole-run savings claim. Real execution may request new plans at
different times because planning now finishes sooner.

Environment: AMD Ryzen 9 9950X, Python 3.12.13, NumPy 2.2.6, Pink 4.2.0,
Pinocchio 4.0.0, proxsuite 0.7.3 and qpsolvers 4.12.0. Tests were finished before
timing; this was a desktop measurement without CPU affinity or frequency locking.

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

## Reproduction and limits

From the checkout, using an interpreter with the FLASH dependencies:

```bash
PYTHONPATH=src python benchmarks/flash_bounded_queue.py /path/to/rollout-4661a220558140ac9b58f194ecb8f25b --output planning.json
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
