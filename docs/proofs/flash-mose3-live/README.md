# MoSE3 live tracking evidence

The toolbar images show the FLASH demo editor on 2026-12-13. The browser used
temporary settings and camera history. I changed the tracker and pose processing
through the editor while the camera was stopped.

- `surface-controls.png` shows the 2D matching and depth choices.
- `native-controls.png` shows the inputs for MoSE3 only.
- `depth-controls.png` shows the depth source for an RGB-D fit.

I selected eight images, Retain visible and FoundationStereo, then reloaded the
editor and checked that all three choices persisted. Switching back to surface
tracking restored 2D matching and kept Camera history available.

The earlier research replay in `native-output-parity.json` compares six saved
ring and gamepad results with the model's own predictions. The maximum difference
was below 0.0003 pixels. This measures how faithfully FLASH saves the predictions.
A separate reference would be needed to measure physical tracking accuracy.

The camera session, input order, landmark, worker and playback checks exercise
point identity, tracking after a failed pick and the views available for each
tracker. Model visibility can still admit a frame of the occluder after drift.
The demo matching PR includes the ring occlusion replay that exercises that path.
No new GPU benchmark or physical robot run was performed for this change.
