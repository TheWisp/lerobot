# A demo run records the robot's other cameras

Evidence for the pull request that makes a FLASH demo run record the robot profile's other OpenCV cameras
(a wrist camera) and show them in the rollout view.

| File                             | What it shows                                                                                                                                                                                                                                                                                                                                  |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `1-rollout-view-test-images.png` | The rollout view from `test_rollout_shows_each_other_camera_as_it_was_when_the_main_image_arrived`, at its last frame. **Test images, not a real run:** the main view is the history test's random image; the two tiles are flat colours recorded by the test as a "wrist" camera (images to 3.1 s) and a "side" camera that stopped at 1.1 s. |
| `rig_wrist_check.py`             | Opens a profile's other cameras exactly as a run does (`open_other_cameras`) for a few seconds, without the robot, and summarises what was recorded.                                                                                                                                                                                           |
| `2-rig-wrist-check.txt`          | Its output on the SO-107 rig with profile `white_left_wrist` (tracked camera `overhead`, wrist camera 640×480 at 30 fps requested), 5 s, at night with the gripper parked: 85 images, none skipped, one every 60 ms (the camera delivered 16.7 images a second in the dark), about 10 KB each.                                                 |

Not shown: a real demo run with the wrist camera. A run needs the rig's GUI to serve this branch, and that GUI
was not restarted while an arm may be connected to it.
