# Preview a demo and apply its matched points

The examples use **demo with wrist new clean**, recorded on the gamepad
and green ring setup. The hardware run used MoSE3 with four images,
retained visibility and FoundationStereo depth for RGB-D fitting.

## From the recorded demo to the live camera

![Matched gamepad and ring landmarks in the saved images](initial-match.png)

This plot uses the two saved initialization images and the landmark
coordinates from each object's identity file. The labels identify the
same points on both sides. Orange crosses mark rejected demo landmarks.
The gamepad's G1 and the ring's R2 matched. On the ring, 508 of 512
candidate points passed the initial match, including one of the three
landmarks selected for display.

To check the handoff in a saved run, index the arrays `demo_query`,
`live_pixels` and `mapping_valid` by `landmark_indices` in each
`mose3-identity-*.npz`. Compare the reference landmark IDs and live frame
with each saved overlay's anchor IDs and initialization frame. All 45
overlays here retained the same IDs, initial match decisions and starting
frame 15. The run log records a warm camera and completion of all four
stages. It gives no independent measurement of grasp success.

## Stepping through the demo

| Stage 2, gamepad               | Stage 3, green ring            |
| ------------------------------ | ------------------------------ |
| ![Demo frame 344](stage-2.png) | ![Demo frame 473](stage-3.png) |

The editor opened an isolated copy of the demo with the camera stopped.
These screenshots show the selected stage frames. The recorded match
used an earlier image with both objects visible. The hardware run
predates the latest Apply checks. No new robot run was performed.

## Regression coverage

The model preparation, correspondence and geometry-parity suites cover shared
point identities, explicit depth provenance, independently versioned preparation,
reused recorded depth and consistent pose processing. Native mode rejects Apply
before motor connection; metric modes preserve the existing preview sessions.
The warm-worker tests exercise serialized Apply, automatic completion and camera
survival. The stage-preview browser tests cover stage changes, failure without
camera freeze, independent clip playback, dragging and the actual input strip.

The execution and bounded-queue suites pass. For the pending-refill regression,
removing the retention of an already solved refill makes the existing test fail:
the dispatched sample sequence jumps from sample 3 to sample 10. With the fix,
the sequence contains every sample in order. This mutation was applied only in a
separate test process; the worktree was not changed.

The browser checks use the compact demo library, live camera settings and
the View options menu. They exercise automatic stopping on completion and
verify that a tracking error clears stale overlays while camera images advance.

## Ring occlusion

On 13 December 2026 I replayed the saved phone-over-ring clip on an RTX 5090
with the repository's pinned MoSE3 source and checkpoint. The question was
whether each update should replace the last visible view of the ring.

| Four-image strategy                    | Clear frames accepted | Covered frames accepted | Last view saved |
| -------------------------------------- | --------------------: | ----------------------: | --------------: |
| Landmark visibility                    |              20 of 25 |                59 of 67 |     3694, phone |
| Visibility and appearance, replay only |              20 of 25 |                 0 of 67 |      3182, ring |

The first strategy reproduced the known failure. The second uses a check
found only in the replay helper. These counts exclude frames with uncertain
visibility and the synthetic reveal at the end. The clip cannot establish
where the hidden ring was or whether tracking would recover when uncovered.
I did not move a physical robot.

To repeat from a checkout with the LFS fixtures and cached model installed,
run the following command from the repository root.

```sh
PYTHONPATH=src:. python -m tests.policies.flash.mose3_retention_replay \
  --output /tmp/flash-ring-replay --strategies visible4 appearance_balanced --reveal-probe
```
