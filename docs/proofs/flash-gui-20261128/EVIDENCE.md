# FLASH GUI — evidence

Captured on 2026-11-28 from the GUI served by source commit f5b3da94a, whose GUI
and FLASH code is the same as the GUI PR's (#283). Chromium, driven by
Playwright at a 1600 × 1000 window; each picture is the FLASH tab only. No
console errors and no failed API calls were recorded. It records one capture at
one revision; it is not a design document.

| File                                 | What it shows                                                                                                                                                                     |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `01-video-examples.jpg`              | Video examples: the BOP YCB-Video bleach bottle example paused at frame 76 of 180, with its image point trails and whole-clip scores. The example list is cropped off.            |
| `02-live-camera-saved-recording.png` | Live camera, replaying a saved live recording (no camera opened): frame 16 of 317, the green gamepad and green ring both observed, with masks, surfaces and axes                  |
| `03-demo-editor.png`                 | Demo editor: the recorded demo "Gamepad onto green ring" at frame 320, two selected objects, tracking complete, and three keyframe ranges (robot base, green gamepad, green ring) |
| `04-saved-rollout.png`               | A saved rollout from a robot run on 2026-11-15, played back in the demo editor with its robot log. The run itself was made by an earlier build; only its playback is shown here.  |

Apply to robot, Stop robot and Reset robot were not pressed: no robot was run
with this build.
