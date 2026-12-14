"""`--shard=I/N` (tests/fixtures/ci_shard.py) and the Fork Tests matrix that uses it.

CI runs each pass as N shards on separate runners. A test that lands in no
shard is not run, and nothing reports it, so these pin the two ways that could
happen: the shards of a pass not partitioning it, and a shard row, or a whole
pass, missing from the workflow's matrix.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.fixtures import ci_shard

REPO_ROOT = Path(__file__).resolve().parents[1]


def _items() -> list[SimpleNamespace]:
    """Parametrized tests in files the durations table knows, and in files it does not."""
    table = json.loads(ci_shard.DURATIONS.read_text())
    known = sorted(table, key=table.get, reverse=True)[:6]
    unknown = [f"tests/not_in_table/test_{i}.py" for i in range(7)]
    return [
        SimpleNamespace(nodeid=f"{f}::test_{k}[{p}]") for f in known + unknown for k in range(3) for p in "ab"
    ]


def _shard(items: list[SimpleNamespace], spec: str) -> tuple[list[str], list[str]]:
    kept, deselected = list(items), []
    config = SimpleNamespace(
        getoption=lambda name: spec,
        hook=SimpleNamespace(pytest_deselected=lambda items: deselected.extend(items)),
    )
    ci_shard.pytest_collection_modifyitems(config, kept)
    return [i.nodeid for i in kept], [i.nodeid for i in deselected]


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_the_shards_of_a_pass_run_each_test_once_and_keep_files_whole(n):
    items = _items()
    every = [i.nodeid for i in items]
    shards = []
    for index in range(1, n + 1):
        kept, deselected = _shard(items, f"{index}/{n}")
        assert sorted(kept + deselected) == sorted(every)  # what a shard skips, it reports
        assert kept == [nodeid for nodeid in every if nodeid in kept]  # collection order kept
        shards.append(kept)

    assert sorted(nodeid for shard in shards for nodeid in shard) == sorted(every)
    shard_of_file: dict[str, int] = {}
    for index, shard in enumerate(shards):
        for nodeid in shard:
            assert shard_of_file.setdefault(nodeid.split("::")[0], index) == index, nodeid


@pytest.mark.parametrize("spec", ["0/4", "5/4", "2", "1/4/8", "a/b"])
def test_a_malformed_or_out_of_range_shard_is_refused(spec):
    with pytest.raises(pytest.UsageError):
        _shard(_items(), spec)


def test_every_pass_in_fork_tests_lists_all_of_its_shards():
    job = yaml.safe_load((REPO_ROOT / ".github/workflows/fork_tests.yml").read_text())["jobs"]["fork-pytest"]
    shards: dict[str, list[str]] = {}
    for row in job["strategy"]["matrix"]["include"]:
        shards.setdefault(row["pass"], []).append(row["shard"])
    run = next(step["run"] for step in job["steps"] if 'case "$PASS"' in step.get("run", ""))
    assert set(shards) == set(re.findall(r"^\s*(\w+)\) args=", run, re.M))  # no pass without rows
    for name, specs in shards.items():
        n = len(specs)
        assert sorted(specs) == sorted(f"{i}/{n}" for i in range(1, n + 1)), name


def test_the_durations_refresh_takes_each_tests_median_and_sums_its_file(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("")

    def report(name: str, test: str, seconds: float, module: str = "tests.test_a") -> str:
        path = tmp_path / name
        path.write_text(
            f'<testsuites><testsuite><testcase classname="{module}" name="{test}" time="{seconds}"/>'
            "</testsuite></testsuites>"
        )
        return str(path)

    # Three copies of the suite ran test_x; the timing pass ran test_slow from the same file.
    reports = [report(f"copy{i}.xml", "test_x", s) for i, s in enumerate([1, 2, 30])]
    reports.append(report("timing.xml", "test_slow", 5))
    reports.append(report("old.xml", "test_y", 9, module="tests.test_renamed_since"))
    assert ci_shard.file_seconds(reports, tmp_path) == {"tests/test_a.py": 7.0}


def test_the_durations_refresh_drops_files_that_no_longer_exist(tmp_path, monkeypatch):
    table = tmp_path / "durations.json"
    table.write_text(json.dumps({"tests/test_ci_shard.py": 1.0, "tests/test_deleted_since.py": 2.0}))
    monkeypatch.setattr(ci_shard, "DURATIONS", table)
    ci_shard.main([])
    assert json.loads(table.read_text()) == {"tests/test_ci_shard.py": 1.0}
