# Live display packet and recording, built once per frame

Captured for `2a323e219` against `origin/main` `2017dee4e`. All replays use one
saved 475-frame live clip (`saved-1711711b`, not in the repository) with its
recorded masks and model depth and its own pipeline settings.

## The history view, before and after

![history view, main vs this change](history-view-before-after.png)

The same three tracked frames — observed, predicted and lost — as the GUI's
history view draws them. Each column is a real GUI server, run one at a time on
a spare port and driven by headless Chromium:

- **before:** `origin/main` (a `git archive` of it) serving a recording that
  main's history writer wrote;
- **after:** this change serving a recording that its writer wrote from the
  same tracker results.

Both recordings come from one replay that ran the tracker step once per frame
and fed its result to both writers. Scratch history and config folders, nothing
of the user's. 0 of 1,132,112 canvas pixels differ on each frame, and the
overlay the page holds is equal apart from its ready time.

The shots were taken at an earlier revision of this commit (`77fc36fe7`).
Since then only the recording index's cache bookkeeping changed and two helpers
moved; the replay below, run at `2a323e219`, shows the files the history view
reads are unchanged.

## Same results as main

One replay, one tracker step per frame. Each frame's result is turned into
packets and saved twice: by main's code (loaded from `git show origin/main`)
and by this change's, into four recordings (main and this change, each as a
60-second live window and as a full rollout recording with its run journal).

| Compared with main                                     | Result                                       |
| ------------------------------------------------------ | -------------------------------------------- |
| both live packets per frame                            | 950 of 950 byte-identical                    |
| `overlay.json`, every retained frame                   | same dict; 34–35 KB smaller each (no spaces) |
| `model_depth.zst`                                      | byte-identical                               |
| `processed.json`, index rows                           | same, apart from ready times                 |
| index byte counts                                      | differ by exactly the files' size difference |
| run journal, all events (`perception.result` included) | same, apart from `time_s`                    |

The replay's tracker reported 131 observed, 12 predicted, 1 initialized and
331 lost frames, so all four object states were compared.

## Timing

The live worker's loop replayed on the tracker thread: the clip's recorded SAM time as
a sleep (the GIL is free, as in a GPU wait), then processed masks, the JPEG,
packet 1, the tracker step, packet 2, the result handed to the recording
writer. Beside it, as live: a camera thread submitting captures at 30 Hz and a
depth stand-in attaching processed frames at the clip's 17.3 Hz, into the real
history writer with a 60-second window prefilled so its index is full size
from the first frame. Main and this change alternated, three runs each, 475
tracked frames per run, on an otherwise idle host.

Median ms per tracked frame:

| Run    | step main | step this PR | interval main | interval this PR |
| ------ | --------: | -----------: | ------------: | ---------------: |
| 1      |      89.6 |         76.9 |         184.1 |            157.2 |
| 2      |      93.4 |         75.8 |         187.2 |            157.0 |
| 3      |      90.1 |         78.9 |         184.3 |            159.6 |
| pooled |  **91.4** |     **77.2** |     **185.5** |        **158.1** |

Packet work after the step: 24.3 → 13.2 ms; before it: 6.2 → 3.5 ms (pooled
medians). Full garbage collections per run: 17–18 on main, 13 here. No frame
was dropped by the writer in any run.

## What each repeated step cost on main

Single-thread replay of main's worker loop (`410dd9391`; these files are
unchanged on `2017dee4e`), median ms per tracked frame unless stated:

| Step                                                      | main        | this change |
| --------------------------------------------------------- | ----------- | ----------- |
| motion-group wireframe links (`SceneGroupOverlay.update`) | 7.4         | 1.8         |
| writer parses the result header                           | 4.0         | 0           |
| writer re-encodes and saves it as `overlay.json`          | 5.0         | a byte copy |
| run journal parses and re-encodes it (rollouts only)      | 5.0 + 4.7   | a byte copy |
| recording index, per writer event (~51 per second)        | 2.36        | 0.19        |
| second packet's mask runs and depth conversion            | 0.46 + 0.37 | 0           |

The index figures are for a full 60-second window (2160 rows) built from the
clip's own index rows; the output was byte-identical in both.
