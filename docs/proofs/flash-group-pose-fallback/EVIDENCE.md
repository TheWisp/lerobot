<!-- Captured evidence for one change: what was observed, not what was designed.
     Design documents live beside the code they describe. -->

# Evidence: the group's pose, not the filter's prediction, when no fit is published

Each recording was tracked twice with the same inputs and settings: once by `main` at `77edd0b66`, once by this
change. Both runs used the same saved masks, the same depth, and one small_gicp thread, so the only difference is
the fallback rule. Tracker method: `group_growing`, which is what the live tracker runs.

## Labelled clips

"Within 20 mm / 20°" counts images whose published pose is within 20 mm (median point distance) and 20° of the label.
An image with no pose is never within.

| clip                              | object | images | with a pose: main → change | within 20 mm / 20°: main → change |
| --------------------------------- | ------ | ------ | -------------------------- | --------------------------------- |
| dexycb-drill-20201002_111923      | drill  | 73     | 70 → 70                    | 56 → 61                           |
| laval-clock-interaction-hard      | clock  | 202    | 150 → 159                  | 30 → 28                           |
| ycb-cracker_box_yalehand0         | box    | 147    | 147 → 0                    | 6 → 0                             |
| dexycb-tomato-can-20201002_105506 | can    | 67     | 67 → 67                    | 32 → 32                           |
| ycb-bleach0                       | bottle | 180    | 180 → 180                  | 83 → 83                           |
| ycb-cracker_box_reorient          | box    | 180    | 179 → 179                  | 116 → 116                         |
| six more YCB clips                |        | 180    | 180 → 180                  | 180 → 180 each                    |

The cracker box never had a usable fit in this clip: there was too little depth, or the surface had been removed.
`main` showed its start pose, frozen in place, on all 147 images (median 84 mm off). Six of those were within the
limit, from before the box moved. The change shows nothing, because no group carries the box.

`2-clock-labelled.jpg`: the clock is bound to a group that holds none of its visible points. On images 42–46 the
change is 85–87 mm off or shows no pose, where `main` was 8–13 mm off; on 63 and 66 it is 21–23 mm off, where `main`
was 4–14 mm. On images 57–60 the change is within the limit where `main` had no pose. Net: 30 → 28.

## Unlabelled clips and editor demos

| recording               | object  | images | with a pose: main → change | images whose pose changed, and why (change)                                     |
| ----------------------- | ------- | ------ | -------------------------- | ------------------------------------------------------------------------------- |
| demo 542a               | ring    | 850    | 798 → 842                  | 153 group pose shown, 6 group pose fails the check, 198 knock-on                |
| demo 542a               | gamepad | 850    | 848 → 848                  | none                                                                            |
| demo 36a6               | ring    | 580    | 563 → 478                  | 85 group pose fails the check, 1 group pose shown, 1 checked fit, 94 knock-on   |
| demo 36a6               | gamepad | 580    | 567 → 550                  | 17 group pose fails the check, 12 group pose shown, 2 checked fit, 365 knock-on |
| demo 39ee               | ring    | 1227   | 1218 → 1218                | 38 group pose shown, 9 group pose fails the check, 3 checked fit, 773 knock-on  |
| demo 39ee               | gamepad | 1227   | 1227 → 1227                | none                                                                            |
| flash-demo-gamepad-cube | cube    | 627    | 607 → 607                  | 125 group pose shown (cube under the gamepad), 152 knock-on                     |
| flash-demo-gamepad-cube | gamepad | 627    | 556 → 572                  | 39 group pose shown, 8 no group, 1 checked fit, 361 knock-on                    |
| flash-demo-dowel-ring   | dowel   | 712    | 685 → 692                  | 33 group pose shown, 2 checked fit, 488 knock-on                                |
| dexycb-blue-mug         | mug     | 71     | 47 → 57                    | 6 group pose shown, 3 checked fit, 1 group pose fails the check, 23 knock-on    |
| rig-yellow-block        | block   | 74     | 55 → 50                    | 5 group pose fails the check, 2 checked fit, 1 knock-on                         |

"Checked fit" means the already checked fit was shown where `main` showed the prediction. "Knock-on" means a
later image whose fit started from a different pose. It counts images whose pose
differs; it does not say which version is better.

`1-542a-ring-under-gamepad.jpg`: the ring is hidden under the gamepad and left there. `main` shows it edge-on beside
the gamepad (image 650) and then no pose (800). The change keeps it under the gamepad, where its edge shows.

`3-36a6-ring-during-grasp.jpg`: from image 788 to 895 the ring is bound to the table's group while the gripper is
on it. `main` held its last fitted pose, which passed the depth check. The table group's pose does not overlap the
visible ring, so the change shows nothing. The overhead camera cannot show where the ring is. At 870 and 890, `main`'s
circle sits on empty table.

## Reproducing

The sweep runs `benchmarks.flash_runtime_benchmark --source-run <run> --settings <settings> --output <dir>` per
clip. The demos run `lerobot.policies.flash.demo_tracking --root <recording> --episode 0 --revision <n>
--depth-source foundation_stereo --settings <settings>`. The settings are the saved fresh-session settings with
`partial_surface_matching`, `fit_view_limit = 1` and `pose_from_earlier_frame` on, and
`shape.registration.threads = 1`.
