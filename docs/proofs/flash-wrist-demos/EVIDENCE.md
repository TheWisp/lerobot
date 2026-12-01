# Wrist camera in FLASH demos: what was observed

Captured 30 Nov 2026 on the desktop the SO-107 rig is attached to. The demo
editor was started on a throwaway editor folder holding copies of two demos
recorded on that rig with the robot profile `white_left_wrist` (a RealSense top
camera and a USB wrist camera): "demo with wrist" (27 Nov) and "EE pose bug
research" (29 Nov). Neither had been tracked.

The timings in file 8 were measured with the code these files were added with.
The screenshots were taken earlier the same day; since then the page gained one
status line, shown while a delete waits, and nothing else that these views draw.

| File                                          | What it shows                                                   |
| --------------------------------------------- | --------------------------------------------------------------- |
| `1-delete-on-each-demo.png`                   | Each demo in the list has its own ×                             |
| `2-confirm-names-the-demo.png`                | The confirmation names the demo and says what is deleted        |
| `3-after-delete-open-demo-stays.png`          | After the other demo is deleted, the open one stays open        |
| `4-wrist-camera-beside-the-top-camera.jpg`    | The wrist stream plays beside the camera objects are tracked on |
| `5-divider-makes-the-wrist-camera-larger.jpg` | The same frame after the divider is dragged to its limit        |
| `6-recorded-depth-before-tracking.jpg`        | Depth view of an untracked demo: the recorded depth             |
| `7-recorded-depth-in-3d-before-tracking.jpg`  | 3D view of the same frame                                       |
| `8-playback-timing-one-camera-vs-two.txt`     | Open, seek and play times of "demo with wrist" on main and here |

Not captured:

- Two wrist cameras. No rig has recorded a FLASH demo with more than one; the
  tests record and play two on the virtual robot.
- The × greyed out while the robot moves, while a recording runs, or while the
  open demo is being tracked. Each needs a running arm or job.
