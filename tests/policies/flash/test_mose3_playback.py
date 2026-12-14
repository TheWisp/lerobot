"""The reference stage follows controller intent, including world stages and waits."""

import json

from lerobot.policies.flash.mose3_playback import execution_stages


def test_stage_timeline_ignores_tracking_fallback_and_keeps_terminal_stage(tmp_path):
    stages = [{"start": n, "end": n} for n in [2, 10, 20, 30]]
    plan = {"keyframes": [{"frame": n} for n in [2, 10, 20, 30]]}
    events = [
        {"kind": "execution.state", "time_s": 1, "state": "ready", "keyframe": 0},
        {"kind": "perception.result", "time_s": 2, "result": {"demo_preview": {"stage_index": 1}}},
        {"kind": "execution.state", "time_s": 3, "state": "reading final state", "keyframe": 1},
        {"kind": "execution.state", "time_s": 4, "state": "waiting: object missing", "keyframe": 1},
        {"kind": "execution.state", "time_s": 5, "state": "moving", "keyframe": 1},
        {"kind": "execution.state", "time_s": 6, "state": "planning", "keyframe": 2},
        {"kind": "execution.state", "time_s": 7, "state": "planning", "keyframe": 3},
        {"kind": "perception.result", "time_s": 8, "result": {"demo_preview": {"stage_index": 1}}},
        {"kind": "execution.state", "time_s": 9, "state": "complete", "keyframe": 4},
    ]
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events) + '{"kind":')
    assert execution_stages(tmp_path, plan, stages) == [
        {"time_s": 1, "stage_index": 0},
        {"time_s": 4, "stage_index": 1},
        {"time_s": 6, "stage_index": 2},
        {"time_s": 7, "stage_index": 3},
    ]
