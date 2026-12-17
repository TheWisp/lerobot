"""Project per-arm annotations onto one ordered sequence of demonstration frames."""

from dataclasses import dataclass, field
from itertools import groupby


@dataclass
class Lane:
    start: int
    end: int
    reference: str
    destination: str
    arms: list[str] | None
    label: str


@dataclass
class Window:
    """Simultaneous lanes share a single approach and a snapshot of each object."""

    start: int
    end: int
    lanes: list[Lane] = field(default_factory=list)

    @property
    def coordinated(self):
        return len(self.lanes) > 1 or self.lanes[0].reference != self.lanes[0].destination

    def stages(self, names):
        # Preview each distinct object once, from the same entry frame used by Apply.
        roles = dict.fromkeys(
            r for lane in self.lanes for r in (lane.reference, lane.destination) if r != "world"
        )
        for role in roles or ["world"]:
            selected = sorted(
                {
                    arm
                    for lane in self.lanes
                    if role in (lane.reference, lane.destination)
                    for arm in lane.arms or []
                }
            )
            yield {
                "start": self.start,
                "end": self.end,
                "reference": role,
                "arms": selected or None,
                "name": names.get(role, "World"),
                "label": "" if self.coordinated else self.lanes[0].label,
            }

    def targets(self, arm_names):
        """One pair of references and interpolation weight per tool per sample.

        Fill uncovered intervals from the neighbouring endpoints so the other
        arm can keep moving without a teleport or a second entry manoeuvre.
        A tool with no lane keeps its original workspace path.
        """
        frames = [[] for _ in range(self.end - self.start + 1)]
        for arm in arm_names or [None]:
            previous = None
            for lane in self.lanes:
                if lane.arms and arm not in lane.arms:
                    continue
                last, source = previous or (self.start, "world")
                for i in range(last + int(previous is not None), lane.start):
                    frames[i - self.start].append(_target(source, lane.reference, i, last, lane.start))
                for i in range(lane.start, lane.end + 1):
                    frames[i - self.start].append(
                        _target(lane.reference, lane.destination, i, lane.start, lane.end)
                    )
                previous = lane.end, lane.destination
            if previous is None:
                for row in frames:
                    row.append(_target("world", "world", 0, 0, 0))
            else:
                last, source = previous
                for i in range(last + 1, self.end + 1):
                    frames[i - self.start].append(_target(source, "world", i, last, self.end))
        return frames


def _target(start, end, frame, first, last):
    u = (frame - first) / (last - first) if last > first else 0.0
    return {"start": start, "end": end, "weight": u * u * (3 - 2 * u)}


def lane_ranges(keys):
    latest, lanes = {}, []
    for key in sorted(keys, key=lambda item: item.frame):
        group = tuple(key.arms or ())
        lane = latest.get(group)
        dest = key.end_reference or key.reference
        if lane and lane.end + 1 == key.frame and (lane.reference, lane.destination) == (key.reference, dest):
            lane.end = key.frame
        else:
            lane = Lane(key.frame, key.frame, key.reference, dest, key.arms, key.label)
            latest[group] = lane
            lanes.append(lane)
    return lanes


def demo_windows(document):
    windows = []
    for start, group in groupby(lane_ranges(document.keyframes), key=lambda lane: lane.start):
        lanes = list(group)
        last = windows[-1] if windows else None
        # All tools starting on this frame enter together, regardless of the
        # order they were marked. A connected transition shares its approach
        # and retreat so a pushed object need not be reacquired at contact.
        joined = (
            last
            and start == last.end + 1
            and any(
                prev.end == last.end
                and prev.arms == lane.arms
                and prev.destination == lane.reference
                and (prev.reference != prev.destination or lane.reference != lane.destination)
                for prev in last.lanes
                for lane in lanes
            )
        )
        if not last or (start > last.end and not joined):
            last = Window(start, start)
            windows.append(last)
        last.end = max(last.end, *(lane.end for lane in lanes))
        last.lanes.extend(lanes)
    return windows
