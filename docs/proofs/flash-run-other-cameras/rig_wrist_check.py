"""Record a robot profile's other cameras for a few seconds, as a demo run does, without the robot.

    PYTHONPATH=<checkout>/src python rig_wrist_check.py PROFILE.json TRACKED_CAMERA OUT_DIR [SECONDS]

Prints how many images each camera gave, how many it skipped, the time between images and the JPEG size.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from lerobot.policies.flash.rollout_cameras import FOLDER, open_other_cameras, read_index
from lerobot.policies.flash.rollout_recording import RunJournal

profile, tracked, out = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2], Path(sys.argv[3])
seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
journal = RunJournal(out)
started = time.perf_counter()
recordings = open_other_cameras(profile, tracked, out, journal)
print(f"opened in {time.perf_counter() - started:.2f} s")
time.sleep(seconds)
for recording in recordings:
    recording.close()
journal.close()
for recording in recordings:
    rows = read_index(out / FOLDER / recording.name)
    numbers, times = np.array([n for n, _ in rows]), np.array([t for _, t in rows])
    gaps = np.diff(times) * 1000
    sizes = [(out / FOLDER / recording.name / f"{n:08d}.jpg").stat().st_size for n in numbers]
    print(
        f"{recording.name}: images {len(rows)}, skipped {int(numbers[-1] - numbers[0] + 1 - len(rows))}, "
        f"interval ms median {np.median(gaps):.1f} p95 {np.percentile(gaps, 95):.1f} max {gaps.max():.1f}, "
        f"JPEG KB median {np.median(sizes) / 1024:.0f}"
    )
