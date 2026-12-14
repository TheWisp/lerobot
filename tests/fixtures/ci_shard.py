"""Run one shard of a pass: ``--shard=I/N`` keeps whole test files assigned to shard I.

CI splits a pass across runners with this, because one 4-vCPU runner can no
longer finish the suite in useful time. The rules that keep the N runners
equivalent to one:

- Whole files move together, so module- and class-scoped fixtures still set up
  once per file, exactly as under ``--dist loadfile``.
- The assignment depends only on the files this invocation selected and the
  durations table, both identical on every shard and every xdist worker, so the
  N shards partition the pass: every selected test runs in exactly one shard.
- Durations only balance the shards. A file missing from the table, or a stale
  entry, costs balance, never coverage.

Refresh the table from the JUnit reports that Fork Tests and Flake Census
upload, passing every report you downloaded:
``python -m tests.fixtures.ci_shard <report.xml>...``.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest

DURATIONS = Path(__file__).with_name("ci_file_durations.json")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--shard",
        default=None,
        metavar="I/N",
        help="Run only the test files assigned to shard I of N (1-based).",
    )


def assign(files: list[str], n: int, seconds: dict[str, float]) -> dict[str, int]:
    """Greedy longest-first assignment of files to n shards; ties break on path."""
    default = statistics.median(seconds.values()) if seconds else 1.0
    load = [0.0] * n
    shard_of: dict[str, int] = {}
    for f in sorted(files, key=lambda f: (-seconds.get(f, default), f)):
        i = min(range(n), key=lambda i: (load[i], i))
        shard_of[f] = i
        load[i] += seconds.get(f, default)
    return shard_of


@pytest.hookimpl(trylast=True)  # after -m/-k deselection: balance what will run
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    spec = config.getoption("--shard")
    if not spec:
        return
    try:
        index, n = (int(x) for x in spec.split("/"))
    except ValueError:
        raise pytest.UsageError(f"--shard={spec}: expected I/N, such as 2/4") from None
    if not 1 <= index <= n:
        raise pytest.UsageError(f"--shard={spec}: I must be between 1 and N")
    seconds = json.loads(DURATIONS.read_text()) if DURATIONS.exists() else {}
    shard_of = assign(sorted({item.nodeid.split("::")[0] for item in items}), n, seconds)
    keep = [item for item in items if shard_of[item.nodeid.split("::")[0]] == index - 1]
    drop = [item for item in items if shard_of[item.nodeid.split("::")[0]] != index - 1]
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


def _file_of(classname: str, root: Path) -> str | None:
    parts = classname.split(".")
    for k in range(len(parts), 0, -1):
        if root.joinpath(*parts[:k]).with_suffix(".py").exists():
            return "/".join(parts[:k]) + ".py"
    return None  # renamed or deleted since the report was written


def file_seconds(reports: list[str], root: Path) -> dict[str, float]:
    """Each test's median time across the reports, summed per file.

    Per test rather than per report, because a report is a different slice in
    each source: the census writes one per pass per copy of the suite, Fork
    Tests one per shard, and a file with `timing` tests is in two passes.
    """
    import xml.etree.ElementTree as ET  # noqa: N817

    times: dict[tuple[str, str], list[float]] = {}
    for report in reports:
        for case in ET.parse(report).getroot().iter("testcase"):
            if case.get("classname"):  # empty for a module skipped at collection
                times.setdefault((case.get("classname"), case.get("name")), []).append(
                    float(case.get("time") or 0)
                )
    totals: dict[str, float] = {}
    for (classname, _), samples in times.items():
        f = _file_of(classname, root)
        if f is not None:
            totals[f] = totals.get(f, 0.0) + statistics.median(samples)
    return totals


def main(reports: list[str]) -> None:
    root = Path(__file__).resolve().parents[2]
    table = json.loads(DURATIONS.read_text()) if DURATIONS.exists() else {}
    table = {f: s for f, s in table.items() if (root / f).is_file()}  # drop renamed and deleted files
    table.update({f: round(s, 1) for f, s in file_seconds(reports, root).items()})
    DURATIONS.write_text(json.dumps(dict(sorted(table.items())), indent=0) + "\n")


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
