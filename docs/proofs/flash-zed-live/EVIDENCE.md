# FLASH live preview on a ZED camera

Evidence for the pull request that lets FLASH preview, track and record with a ZED camera and run demos on
a bimanual OpenArm.

Both images are from the FLASH demo editor's Live view, served by this branch's code on the OpenArm2 rig and
drawn in a browser on that rig. The tracked camera is the rig's fixed ZED-M (`top`, 1280×720), read through
the ZED live camera with the depth source set to **Sensor**, the depth the ZED SDK computes.

| File               | What it shows                                                                                                                                  |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `1-depth-view.png` | The Depth view: ZED sensor depth, 0.43–1.20 m, 0.9% of pixels with no depth. The label reads "RealSense depth"; that label is wrong for a ZED. |
| `2-3d-view.png`    | The 3D view of the same camera: its colour image placed at its depth.                                                                          |

The robot profile is `openarm2_dual_verified_zed`, copied into a scratch config folder with these changes:

- The two wrist cameras point at `/dev/v4l/by-path/...` instead of `/dev/video0` and `/dev/video2`. The
  cameras had re-enumerated, so the saved paths no longer open them, and the preview refuses to start when
  any of the profile's cameras fails to open. Which wrist camera is the left one is a guess from the images.
- `geometry_path` points at a stand-in camera pose (identity). The profile has none, because no camera
  calibration has been saved for this rig. The Depth view does not use it.

Not shown: a demo recorded or run on the OpenArm. That needs both arms calibrated against the camera, a
saved rest position, and a session with the arms connected.
