# Live display packet and recording, built once per frame

Captured against `origin/main` `2017dee4e`. All replays use one saved 475-frame
live clip (`saved-1711711b`, not in the repository) with its recorded masks
and model depth and its own pipeline settings.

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

The shots predate the final revision of this change. What the page receives
depends only on the saved files' contents: the history view's server parses
them and encodes the page's packet itself with the standard library. The replay
below shows those contents are the same as main's.

## Same results as main

One replay, one tracker step per frame. Each frame's result
is turned into packets and saved twice: by main's code (loaded from
`git show origin/main`) and by this change's, into four recordings (main and
this change, each as a 60-second live window and as a full rollout recording
with its run journal).

| Compared with main                                     | Result                                                                               |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------ |
| both live packets per frame                            | 950 of 950: header reads back the same; depth, sensor depth and image byte-identical |
| `overlay.json`, every retained frame                   | same dict; about 35 KB smaller on average (no spaces)                                |
| `model_depth.zst`                                      | byte-identical                                                                       |
| `processed.json`, index rows                           | same, apart from ready times                                                         |
| index byte counts                                      | differ by exactly the files' size difference                                         |
| run journal, all events (`perception.result` included) | same, apart from `time_s`                                                            |

The header text differs from the standard library's in number formatting
(`1e-5` for `1e-05`) and in writing non-ASCII text as UTF-8 rather than `\u`
escapes. The replay's tracker reported 160 observed, 1 predicted,
1 initialized and 313 lost frames, so all four object states were compared.

The live view reads the header with the browser's `JSON.parse`. Node's
`JSON.parse` read orjson's and the standard library's text of 475 replay headers
as deep-equal values (475 of 475).

## Timing

The live worker's loop replayed on the tracker thread: the clip's recorded SAM time as
a sleep (the GIL is free, as in a GPU wait), then processed masks, the JPEG,
packet 1, the tracker step, packet 2, the result handed to the recording
writer. Beside it, as live: a camera thread submitting captures at 30 Hz and a
depth stand-in attaching processed frames at the clip's 17.3 Hz, into the real
history writer with a 60-second window prefilled so its index is full size
from the first frame. Main and this change alternated in one session, three
runs each, 475 tracked frames per run, on an otherwise idle host.

Median ms per tracked frame:

| Run    | step main | step this change | interval main | interval this change |
| ------ | --------: | ---------------: | ------------: | -------------------: |
| 1      |      90.2 |             74.1 |         184.2 |                150.0 |
| 2      |      89.5 |             78.2 |         185.5 |                154.7 |
| 3      |      91.1 |             76.7 |         185.5 |                152.1 |
| pooled |  **90.5** |         **76.6** |     **185.0** |            **152.6** |

Packet work after the step: 23.6 → 7.1 ms; before it: 6.2 → 3.5 ms (pooled
medians). Full garbage collections per run: 16–17 on main, 13 here. No frame
was dropped by the writer in any run.

## What each repeated step cost on main

Single-thread replay of main's worker loop (`410dd9391`; these files are
unchanged on `2017dee4e`), median ms per tracked frame unless stated:

| Step                                                      | main        | this change |
| --------------------------------------------------------- | ----------- | ----------- |
| motion-group wireframe links (`SceneGroupOverlay.update`) | 7.4         | 1.8         |
| packet header encode                                      | 4.6         | 0.5         |
| writer parses the result header                           | 4.0         | 0           |
| writer re-encodes and saves it as `overlay.json`          | 5.0         | a byte copy |
| run journal parses and re-encodes it (rollouts only)      | 5.0 + 4.7   | a byte copy |
| recording index, per writer event (~51 per second)        | 2.36        | 0.19        |
| second packet's mask runs and depth conversion            | 0.46 + 0.37 | 0           |

The header encode figures are `json.dumps` and `orjson.dumps` of the replay's
475 headers, best of three per header. The index figures are for a full
60-second window (2160 rows) built from the clip's own index rows; the output
was byte-identical in both.
