<!-- Captured evidence for one change: what was observed, not what was designed.
     Design documents live beside the code they describe. -->

# Pose from an earlier frame: a still gamepad, 4 robot demos and 12 labelled clips

Every case was replayed through the live tracker with the shared default
settings and one small_gicp thread, so the runs are repeatable: once with
`pose_from_earlier_frame` off (main's behaviour) and once with it on. No run on
the robot was made; that is the gap in this evidence.

The setting controls one thing: where the centre sits on the tracked surface.
So the main measure here needs no truth pose: while an object does not move,
its centre must not move either. Errors against labelled or hand-placed truth
poses follow as the regression check.

## Tracking is the same with the setting on or off

In all 16 replays below (20 tracked objects) the tracker's own pose at every
image, its status at every image, the images without a pose and the stored
surface at the end are bit-identical between the two runs. With the setting
off, the published pose is the tracker's own. Only the published pose differs.

## The still gamepad under the arm

`still_gamepad.mp4` replays `tests/policies/flash/fixtures/pregrasp_drift_20261201/`.
The gamepad never moves. The cable covers it from image 272 to 345; then the
gripper moves in over its left end, and image 388 is the last one before the
gripper pushes on it. The left side is off and the right side is on. The white
outline is where the gamepad is; the yellow outline, the dot and the red/green
lines are the published pose, its centre and its axes.

![image 388](still_gamepad_image_388.jpg)

![the centre's distance from where it was, at every image](centre_over_images.png)

| Centre's distance from where it was (median / largest) | Off            | On            |
| ------------------------------------------------------ | -------------- | ------------- |
| Before the cable (images 250-271)                      | 0.5 / 2.5 mm   | 0.4 / 2.4 mm  |
| Under the cable (images 272-345)                       | 12.6 / 16.1 mm | 3.7 / 11.6 mm |
| After the cable (images 346-388)                       | 17.5 / 18.4 mm | 6.3 / 6.7 mm  |
| Pose at image 388                                      | 18.4 mm / 8.6° | 6.7 mm / 6.0° |

The earlier frame is the first image throughout. It comes back to 6.7 mm, not
to zero, because it is fitted to the tracker's surface, and that surface has
not come back either: at image 388, 304 of its 598 points are points the camera
does not see, and 187 of those lie more than 3 mm off the gamepad's face. At
119 of them the depth the tracker uses has no value, so it cannot correct or
remove them. Fitted to only the points the camera sees, the centre is 0.9 mm
from its place at images 289 and 300, and 2.0 mm at image 345.

## Four robot demos, at rest after the gripper has let go

While the gamepad lies at rest, its centre should not move. Distance from where
the centre was at the first image at rest:

| Centre at rest (median / largest) | Off            | On             |
| --------------------------------- | -------------- | -------------- |
| demo with wrist new clean         | 0.07 / 0.16 mm | 0.99 / 2.07 mm |
| 22 Nov                            | 0.10 / 1.49 mm | 0.39 / 1.95 mm |
| Gamepad onto green ring           | 0.17 / 0.32 mm | 0.47 / 1.03 mm |
| 27 Nov 18:47                      | 0.28 / 0.58 mm | 0.12 / 0.28 mm |

The published pose is a new fit at every image and is not filtered, so at rest
it moves more from image to image than the tracker's own.

Regression check against the truth at rest, a fit of the first image's points to
the resting gamepad's depth (to five hand labels in 27 Nov 18:47) with the white
cross and buttons checked by eye. In the picture the cyan points are the first
image's points under each pose, and the magenta ones are those on the cross and
buttons.

![the four demos at rest](at_rest.jpg)

| Gamepad at rest against the truth (median) | Off             | On               | Earlier frame advanced |
| ------------------------------------------ | --------------- | ---------------- | ---------------------- |
| demo with wrist new clean                  | 11.1 mm / 32.3° | 1.5 mm / 0.3°    | never                  |
| Gamepad onto green ring                    | 6.9 mm / 15.1°  | 3.8 mm / 10.5°   | never                  |
| 27 Nov 18:47                               | 51.2 mm / 98.2° | 40.7 mm / 107.1° | 6 times                |
| 22 Nov                                     | 5.6 mm / 51.6°  | 13.0 mm / 26.4°  | 4 times                |

In 22 Nov and 27 Nov 18:47 the gripper covers most of the gamepad while it is
carried, the tracker's own surface is off the gamepad for long stretches, and
the earlier frame advances then; an advance keeps the centre it had at that
moment.

## Twelve labelled clips

Regression check. An image counts as correct when the published pose is within
20 mm and 20° of the label. Each cell is correct / wrong / no pose, then the
median error.

| Clip                      | Off                              | On                               |
| ------------------------- | -------------------------------- | -------------------------------- |
| DexYCB drill              | 57 / 13 / 3 (10.5 mm / 6.0°)     | 56 / 14 / 3 (12.9 mm / 6.3°)     |
| DexYCB tomato can         | 31 / 36 / 0 (24.0 mm / 38.4°)    | 32 / 35 / 0 (23.6 mm / 42.3°)    |
| Laval clock               | 30 / 120 / 52 (80.1 mm / 119.3°) | 30 / 120 / 52 (78.7 mm / 119.7°) |
| YCB bleach0               | 84 / 96 / 0 (18.4 mm / 16.1°)    | 83 / 97 / 0 (17.4 mm / 28.5°)    |
| YCB bleach hard           | 177 / 3 / 0 (5.7 mm / 3.2°)      | 180 / 0 / 0 (4.3 mm / 2.5°)      |
| YCB cracker box reorient  | 116 / 63 / 1 (6.9 mm / 1.9°)     | 116 / 63 / 1 (3.9 mm / 2.4°)     |
| YCB cracker box yalehand0 | 6 / 141 / 0 (83.9 mm / 14.9°)    | 6 / 141 / 0 (83.9 mm / 14.9°)    |
| YCB mustard0              | 180 / 0 / 0 (6.0 mm / 3.4°)      | 180 / 0 / 0 (2.3 mm / 2.4°)      |
| YCB mustard easy          | 180 / 0 / 0 (2.3 mm / 1.8°)      | 180 / 0 / 0 (1.8 mm / 1.1°)      |
| YCB sugar box1            | 180 / 0 / 0 (1.3 mm / 0.9°)      | 180 / 0 / 0 (0.7 mm / 0.0°)      |
| YCB sugar box yalehand0   | 180 / 0 / 0 (6.7 mm / 5.1°)      | 180 / 0 / 0 (5.6 mm / 3.5°)      |
| YCB tomato soup can       | 180 / 0 / 0 (6.5 mm / 10.4°)     | 180 / 0 / 0 (6.3 mm / 10.3°)     |
| All 12                    | 1401 / 472 / 56                  | 1403 / 470 / 56                  |

## Cost

Each robot demo replayed once with the setting off and once on, one after the
other with nothing else running, with the shared default settings (two
small_gicp threads), on an AMD Ryzen 9 9950X with an RTX 5090. Each demo tracks
two objects, which the tracker handles in parallel.

| Demo                      | Publishing the pose, per object and image (median / 95% / largest) | Whole step per image, off → on (median / 95%) |
| ------------------------- | ------------------------------------------------------------------ | --------------------------------------------- |
| demo with wrist new clean | 1.8 / 2.4 / 6.1 ms and 1.5 / 2.3 / 5.3 ms                          | 90.2 / 105.6 → 92.7 / 108.5 ms                |
| 22 Nov                    | 1.7 / 3.4 / 10.2 ms and 1.4 / 2.3 / 3.9 ms                         | 87.8 / 107.2 → 90.7 / 110.5 ms                |
| Gamepad onto green ring   | 2.7 / 4.2 / 7.9 ms and 1.8 / 2.6 / 8.9 ms                          | 89.3 / 103.3 → 93.1 / 108.8 ms                |
| 27 Nov 18:47              | 2.8 / 3.6 / 7.8 ms and 1.4 / 3.6 / 7.7 ms                          | 88.9 / 102.8 → 91.6 / 106.0 ms                |
| All four                  | 1.8 / 3.4 / 10.2 ms                                                | 89.5 / 105.2 → 92.3 / 108.5 ms                |

The setting adds one registration per object per image, two on an image where
the earlier frame advances, and nothing else; the tracker's own work is the same
with it on or off.

## Frame-to-frame movement

Over the 386 images before the grasp in which the gamepad lies still, the
published pose moves from one image to the next by:

|             | Off (median / 95% / largest) | On (median / 95% / largest) |
| ----------- | ---------------------------- | --------------------------- |
| Centre      | 0.10 / 0.72 / 1.97 mm        | 0.11 / 1.20 / 4.49 mm       |
| Orientation | 0.05 / 0.30 / 1.11°          | 0.12 / 1.01 / 6.94°         |

## The setting in the GUI

Live tab, "Advanced pipeline settings…", captured from the page the GUI tests
boot, with the real field list.

![the setting](setting.png)
