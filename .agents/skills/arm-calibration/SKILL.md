---
name: arm-calibration
description: Calibrate or audit a robot tool point and fixed RGB-D camera relative to one or more arm bases from hand-guided touches. Use for FLASH setup, ArUco contact capture, checking saved geometry or repeating the procedure on another arm family.
---

# Calibrate one arm at a time

The deliverables for **each arm** are a tool offset in a named link frame and a
rigid `T_base_cam` mapping optical XYZ (right, down, forward, metres) into that
arm's base. The arms can be mounted anywhere around the same **fixed** camera.
A moving mount needs time-dependent transforms. Motor calibration, camera
intrinsics and this measurement serve different purposes. Preserve all three.

## Establish what is connected

- With no operator present, poor visibility or uncertain device identity, work
  offline with saved observations. Keep the robot parked. Never infer readiness
  for powered motion from a good fit.
- Inspect the configured follower, actual device identities and existing
  measurements. Save a copy before changing a profile. A port number can change
  after reconnection. Verify the side and follower against the saved actuator
  IDs, offsets and ranges. A leader may respond on the expected follower port.
  Resolve mismatches before capture. Use one owner per bus and camera.
- Identify the arm's joint order, units, limits, signs, zero convention, fixed
  wrist link and contact point. Check forward kinematics (FK) against the
  robot's runtime adapter. A normalized action value is not an angle. Use
  measured joint states, including the gripper state when it affects the tip.
- Use the platform's supported hand-guiding procedure with an operator present.
  Explain who supports and moves the arm, how to record and how to stop.
  Check that the state reader does not enable drives or write configuration.
  For SO107, check the side-specific alignment in
  `src/lerobot/robots/so107_description/joint_alignment.py`. For OpenArm2,
  read the repository's `openarm2` skill and verify the CAN mapping, gravity
  support, link and units anew. Never transfer another robot's torque procedure.

## Freeze the camera reference

1. Ask for flat, separated markers across the **current arm's reach**, near
   and far. Check coverage in the image before asking for more. Reserve a
   shared location for a later independent check if both arms can reach it.
2. Record stream identity, resolution, rotation, intrinsics, depth units and
   alignment to colour. Detect marker IDs and corners over several stable
   frames. Resolve duplicate IDs or ambiguous detections before proceeding.
3. Estimate the surface from valid depth inside each marker. For example,
   fit a plane to the central 70% over a short burst and intersect the corner
   ray with it. Check measured against printed size. Investigate a mismatch
   in units or registration before fitting. Never fit a global scale.
4. Save corner pixels, optical XYZ and an annotated still **before** the hand
   hides anything. Recheck the layout afterwards. Discard affected samples
   if the camera, base or paper moved.

## Guide the operator through two distinct phases

Show a zoomed image with one crosshair, the physical corner of the black
square, marker ID, phase, progress, Capture and Undo. The marker's decoded
corner order rotates with the paper. Give one instruction at a time.
Capture only on acknowledgement after a short, stable burst of readings.
Save timestamp, side, raw state, units, FK link pose, phase and target locally.

| Phase   | What to say                                                                                  | What to check                                                                                                                      |
| ------- | -------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Pivot   | “Keep the same tip on this dot. Change the wrist angle, then capture.”                       | Use several tilts and rolls about different axes. Keep the same jaw opening. Six or more distinct orientations are a useful start. |
| Switch  | “Pivot complete. Now move the tip to the new highlighted corner. Tell me when you're there.” | Pause and wait. Never advance from pivot to corner collection on a counter alone.                                                  |
| Corners | “Touch this marked corner once. Hold still and capture.”                                     | Start with six or more well-spread corners. Include both axes of the workspace.                                                    |

Compare distances between successive FK tip positions with the measured
corner spacing. A rigid transform preserves distances. If the target moved
across the tray but the tip stayed put, pause, show the two targets and ask
which point was touched. Keep confirmed same-point samples as pivots. Recapture
missing corners. Never relabel an ambiguous sample from its fit alone.

## Fit offline and verify

Run `python scripts/fit_touches.py /path/to/session.json` from this skill's
directory with NumPy. Supply one arm per file. The JSON object has two lists.

- `pivots` contains one object per stationary-tip orientation, each with
  `anchor`, a 4×4 base-from-link FK matrix in metres.
- `contacts` contains one object per distinct corner with the same `anchor`
  field plus `cam_depth_m`, the corresponding three optical coordinates.

The script prints a candidate only. It solves for the common tip, then fits a
proper rigid transform. Inspect pivot conditioning, pivot and camera RMS,
the worst pair of contact indices (zero-based) and each held-out error in mm.
Near-parallel wrist poses or nearly collinear corners need more variety.
Compare the worst errors with the task's tolerance. A small training residual
alone cannot establish grasp accuracy.

The script holds joint calibration fixed. If residuals vary with posture,
check units, side and kinematics first. For a platform with a joint refinement
solver, constrain observable corrections and use the original joint samples.
Base rotation can absorb a first-joint bias. Tool offset can absorb wrist roll.
Refit **all** learned parameters with each validation corner excluded.
Replaying FK corrected using every corner gives an optimistic holdout.

Verify a fresh point near the task, and compare the two arms' independent
touches of a shared point in camera coordinates using inverse transforms.
Report unverified arms and residuals separately. Recheck whenever hardware
moves, even if serial numbers match.

## Hand off to FLASH

Keep raw captures, device IDs and profiles outside Git. Follow the target
adapter's geometry schema. For Bi-SO107 see the Bimanual SO107 section of
`src/lerobot/policies/flash/README.md`. Save a candidate separately from motor
files. Reload it through `RobotGeometry`, replay the measured states through
the recorded Cartesian model, and check both sides and camera identity before
selecting the profile. A new robot family needs its own FK and IK adapter for
execution. Keep physical replay separate from calibration.
