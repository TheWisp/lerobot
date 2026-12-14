# Inspect a saved MoSE3 rollout

The editor opened an isolated copy of **demo with wrist new clean** from
December 13. The recording contains the overhead and wrist images, controller
events and MoSE3 inputs from a robot run. No camera or robot was started
during playback. The editor used the saved data through its normal API.

## Follow the intended stage

| Rollout frame      | Controller stage | Tracker reference |
| ------------------ | ---------------- | ----------------- |
| [463](stage-2.png) | 2, gamepad       | 2, gamepad        |
| [654](stage-3.png) | 3, ring          | 3, ring           |
| [743](stage-4.png) | 4, world         | 2, gamepad        |

The controller entered stage 4 about 0.18 seconds before frame 743.
The reference showed stage 4 even though the tracker reported the gamepad.
Seeking from frame 654 back to 463 restored stage 2.

## Inspect the ring at frame 654

The [saved inputs](ring-inputs.png) show initial frame 15, retained
frame 616 and frames 641 and 654. The model reported the ring landmark
hidden in the two newest images. The [diagnostics](diagnostics.png) show
that only one of three ring landmarks matched at initialization, before
the gamepad covered it. The fit and motor residuals cannot establish
physical grasp accuracy.

The [delete confirmation](delete-confirmation.png) reported 979.6 MB.
The operator cancelled the dialog and kept the source demo and rollout.

## Regression coverage

The rollout browser tests exercise saved reference/clip/input-window playback,
controller-intended stage selection when perception reports a different stage,
full-viewport dragging, provider-specific view controls and deletion through the
real endpoint. The prefetch regression introduces delayed image responses and
checks that processed captures are displayed rather than skipped. Node checks
cover reset from rollout without switching the editor to live view.

Backend checks cover stage timing, no future input window during playback,
separate accepted/rejected/model residual distributions, feedback versus the
command actually in force, storage accounting and active-run deletion refusal.
Deleting a completed rollout keeps its source demo and a separate warm camera.
Reset refuses to interrupt active execution.
