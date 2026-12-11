<!-- Captured evidence for one change: what was observed, not what was designed.
     Design documents live beside the code they describe. -->

# Evidence: an image that shows too little of the stored surface changes nothing

Each recording was tracked twice with the same inputs and settings: once by `main` at `203db89d0`, once by this
change at its defaults (`min_visible_surface_share` 0.6, `min_visible_surface_points` 12). Both runs used the same
saved masks, the same depth, and one small_gicp thread. Tracker method: `group_growing`, which is what the live
tracker runs. Every row is one replay.

## The failure, and what the rule counts

`1-ring-covered-by-gamepad.jpg`: editor demo 542a, overhead camera. A gamepad is put down on a ring.

| image | stored points that should face the camera | of those, seen in this image | visible share | fit used? |
| ----- | ----------------------------------------- | ---------------------------- | ------------- | --------- |
| 456   | 366                                       | 357                          | 98%           | yes       |
| 484   | 494                                       | 303                          | 61%           | yes       |
| 492   | 370                                       | 96                           | 26%           | no        |

At image 492 the fit to the visible sliver passes the geometry checks. `main` publishes it through the fitted-pose
fallback, and the ring is drawn tipped 52° from where it rests. With the change the image is set aside and the
group's pose is published: 4° from rest.

## Editor demos

The ring lies still over the images scored. "Wrong" is a published pose whose centre is more than 10 mm, or whose
axis is more than 20°, from the ring's pose at rest.

| demo | images scored | right: main → change | wrong: main → change | no pose: main → change |
| ---- | ------------- | -------------------- | -------------------- | ---------------------- |
| 542a | 470–849 (374) | 338 → 318            | 29 → 0               | 7 → 56                 |
| 36a6 | 700–984 (283) | 66 → 70              | 117 → 0              | 100 → 213              |

The gamepad in the same demos has no reference pose to score against. It has a pose on 840 → 836 of 841 images in
542a and on 548 → 478 of 578 in 36a6.

In both demos the ring stays covered to the last image, so neither shows what happens once the cover is removed.

## Labelled clips

"Right" is a published pose within 20 mm (median point distance) and 20° of the label; "wrong" is a published pose
outside that.

| clip                              | right: main → change | wrong: main → change | no pose: main → change |
| --------------------------------- | -------------------- | -------------------- | ---------------------- |
| dexycb-drill-20201002_111923      | 62 → 26              | 9 → 0                | 3 → 48                 |
| dexycb-tomato-can-20201002_105506 | 33 → 33              | 35 → 33              | 0 → 2                  |
| laval-clock-interaction-hard      | 29 → 20              | 131 → 4              | 43 → 179               |
| ycb-bleach0                       | 84 → 85              | 97 → 92              | 0 → 4                  |
| ycb-bleach_hard_00_03_chaitanya   | 181 → 159            | 0 → 0                | 0 → 22                 |
| ycb-cracker_box_reorient          | 117 → 107            | 63 → 0               | 1 → 74                 |
| ycb-cracker_box_yalehand0         | 1 → 1                | 0 → 0                | 147 → 147              |
| ycb-mustard0                      | 181 → 181            | 0 → 0                | 0 → 0                  |
| ycb-mustard_easy_00_02            | 181 → 181            | 0 → 0                | 0 → 0                  |
| ycb-sugar_box1                    | 181 → 181            | 0 → 0                | 0 → 0                  |
| ycb-sugar_box_yalehand0           | 181 → 180            | 0 → 0                | 0 → 1                  |
| ycb-tomato_soup_can_yalehand0     | 181 → 179            | 0 → 0                | 0 → 2                  |
| all twelve                        | 1412 → 1333          | 335 → 129            | 194 → 479              |

The change removes 206 wrong poses and 79 right ones. The largest losses of right poses are the drill (36), the
hard bleach bottle (22), the reoriented cracker box (10) and the clock (9). A hand grasps the drill: on `main`, 43 of
the 48 images that showed 30–60% of its stored surface had a right pose, and the change sets those images aside.

With the change there are 24 stretches without a pose on these clips. 13 end with a right pose, 5 end with a wrong
pose, and 6 last to the end of the clip. Three of those six end a clip where `main`'s last pose was right: the drill
(its last 41 images), the hard bleach bottle (10) and the soup can (2). An object that stays more covered than the
line allows gets no correction for as long as that lasts, and these clips have no group to carry it.

## Live clips

These have no labels, so only the number of images with a pose can be compared.

| clip                           | images | no pose: main → change | images set aside by the rule |
| ------------------------------ | ------ | ---------------------- | ---------------------------- |
| green cube, moved by hand      | 223    | 34 → 34                | 0 (identical to `main`)      |
| aeroplane, moved by hand       | 194    | 25 → 25                | 0 (identical to `main`)      |
| aeroplane 2, moved by hand     | 215    | 65 → 76                | 10                           |
| aeroplane 3                    | 475    | 321 → 382              | 59                           |
| ring                           | 152    | 18 → 14                | 26                           |
| ring 2                         | 80     | 0 → 0                  | 0 (identical to `main`)      |
| yellow ball                    | 344    | 5 → 10                 | 9                            |
| clip 747dd29b                  | 462    | 246 → 177              | 21                           |
| gamepad carried in the gripper | 38     | 1 → 13                 | 15                           |

## Where the line is

The same rule was replayed at six lines on a copy of `main` with the line read from an environment variable. At 60%
that copy and this change publish the same pose on every image of every recording above (5021 object-images in the
demos and live clips, 1941 labelled images).

| line   | labelled: right / wrong / no pose | wrong ring poses, 542a | wrong ring poses, 36a6 |
| ------ | --------------------------------- | ---------------------- | ---------------------- |
| `main` | 1412 / 335 / 194                  | 29                     | 117                    |
| 40%    | 1368 / 163 / 410                  | 0                      | 6                      |
| 50%    | 1346 / 138 / 457                  | 0                      | 4                      |
| 60%    | 1333 / 129 / 479                  | 0                      | 0                      |
| 75%    | 1317 / 33 / 591                   | 0                      | 0                      |
| 80%    | 1303 / 16 / 622                   | 0                      | 0                      |
| 90%    | 1241 / 1 / 699                    | 0                      | 48                     |

The default is bounded on both sides by a measurement, not derived from a noise model:

- **Below.** At 40% and 50% a wrong ring pose is still accepted in demo 36a6. The highest share among them is 57.8%
  (images 765 and 769).
- **Above.** In the committed sparse ring recording (`tests/policies/flash/fixtures/motion_recovery_20261117`) the
  ring is recovered at a right pose on images that show 63.5% and 67.8% of its stored surface, with no group to
  carry it. A 75% line loses both, and
  `test_sparse_recording_recovers_and_tracks_following_frames[ring-checked_fit]` fails.
- **Above, second.** An aeroplane turned by hand in full view reads between 78% and 100%. At 80% that clip goes
  from 25 images without a pose to 136. At 90% the gamepad resting on the ring leaves the ring's mask on the
  gamepad; that fit reads 90% and is 19 mm off.

60% lies inside a window about six points wide. A recording outside this set could close it.

## What the share is counted against

`2-what-the-share-is-counted-against.jpg`. The base is the stored surface as it is on that image, so it moves.

| what happens                            | stored points | should face the camera | seen | share |
| --------------------------------------- | ------------- | ---------------------- | ---- | ----- |
| aeroplane just selected (image 558)     | 863           | 863                    | 863  | 100%  |
| aeroplane turned by hand (image 1035)   | 1681          | 1323                   | 1042 | 79%   |
| aeroplane turned again (image 1695)     | 2091          | 1849                   | 1652 | 89%   |
| ring, nothing covers it (image 456)     | 369           | 366                    | 357  | 98%   |
| ring, the gamepad covers it (image 492) | 512           | 370                    | 96   | 26%   |

- Within one recording the stored surface grows 1.3 to 6.5 times with the rule on.
- The largest loss of stored points on one image is 10% with the rule on (cracker box, 424 points). On `main` it is
  21%.
- The stored surface can hold wrong points. The ring's grew from 369 to 512 points while the gamepad approached,
  although the ring did not change; 76 of those points lie more than 3 mm from the surface stored at image 456.
  Counting on the old points alone moves the share by 5 points or less on those images.
- A drifting pose inflates the base. On `main` the bleach bottle's base grows from 263 to 943 points while its pose
  drifts 38 mm, and the share stays between 58% and 67%. The rule cannot see that kind of error.

## Too few points

In the 3646 images with a fit in the demos and live clips, 90 show fewer than 12 stored points. Their share is 2.9%
or less, so the share already sets them aside, and the smallest base on any image is 36 points. The 12-point floor
therefore decides no image in these recordings. It is covered by `tests/policies/flash/test_visible_surface.py` on
a synthetic plate only.

## Settings

`3-settings-fields.png`: the live tracker's "Advanced pipeline settings" in a GUI served from this change, with no
camera and no tracker running. The field list and both values (60 and 12) came from the server's own
`/api/run/flash/tracking/shared-defaults`.

The live view's text for a pose lost this way ("Too little of the saved surface is in view") was not captured on a
running tracker. `tests/policies/flash/test_visible_surface.py` passes a session's result for such an image through
the function live history and video results use, and checks the text and the recorded counts.

## Time

Counting the share takes 1.1 to 3.4 ms per image at the median (largest: 8.8 ms), which is 2% to 6% of the time
`GrowingSurfaceSession.update` takes for that object. Measured in replay on the development workstation with one
small_gicp thread, on two live clips and demo 36a6 (stored surfaces of up to 2091 points). Not measured on the
rig or as a live frame interval.

## Not measured

- How much one replay varies. Earlier evidence for the group-pose fallback found that a difference of a few images
  on one clip is within that variation; the scatter was not re-measured for this change.
- Whether the labelled right poses the rule sets aside were on objects really that covered. Their share is counted
  against a stored surface that had grown several times since selection, and no one checked the images by eye.
- An object selected while it is half hidden.
- What happens on the rig once a cover is removed. The labelled-clip stretches above are the only measurement of
  getting a pose back.
