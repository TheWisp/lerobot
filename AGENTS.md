This file provides guidance to AI agents when working with code in this repository.

> **User-facing help → [`AGENT_GUIDE.md`](./AGENT_GUIDE.md)** (SO-101 setup, recording, picking a policy, training duration, eval — with copy-pasteable commands).

## Project Overview

LeRobot is a PyTorch-based library for real-world robotics, providing datasets, pretrained policies, and tools for training, evaluation, data collection, and robot control. It integrates with Hugging Face Hub for model/dataset sharing.

## Tech Stack

Python 3.12+ · PyTorch · Hugging Face (datasets, Hub, accelerate) · draccus (config/CLI) · Gymnasium (envs) · uv (package management)

## Development Setup

```bash
uv sync --locked                            # Base dependencies
uv sync --locked --extra test --extra dev   # Test + dev tools
uv sync --locked --extra all                # Everything
git lfs install && git lfs pull             # Test artifacts
```

## Key Commands

```bash
uv run pytest tests -svv --maxfail=10                 # All tests
DEVICE=cuda make test-end-to-end                      # All E2E tests
pre-commit run --all-files                           # Lint + format (ruff, typos, bandit, etc.)
```

## Skills

`.agents/skills/` holds the conventions that are too long for this file and
too specific to guess. Each is a `SKILL.md` meant to be read in full before
doing the thing it names, not skimmed afterwards.

| Skill               | Read before                                                                              |
| ------------------- | ---------------------------------------------------------------------------------------- |
| `pull-request`      | opening a PR, rewriting a body, or preparing a branch for review                         |
| `verifying-changes` | writing tests for a fix, auditing a branch, or calling something proven                  |
| `flash-terminology` | using, explaining, or introducing FLASH tracking terminology in any response or artifact |
| `flash-settings`    | [adding a FLASH setting or changing persistence](.agents/skills/flash-settings/SKILL.md) |
| `design-doc`        | writing or reviewing a design document                                                   |
| `gui-async-hygiene` | changing anything under `src/lerobot/gui`                                                |
| `remote-rig`        | running training, inference or the GUI on another machine                                |
| `openarm2`          | OpenArm2 hardware, CAN faults, gripper configuration                                     |

**Agents do not find these the same way, and one of them does not find them
at all.** Claude Code reads `.claude/skills/`, which symlinks here, and offers
each skill by name without being asked. Codex loads skills from
`$CODEX_HOME/skills` (`~/.codex/skills`) and does not scan the project, so a
skill sitting in this repository is invisible to it until installed:

```bash
# once per machine, from the bundled skill-installer
~/.codex/skills/.system/skill-installer/scripts/install-skill-from-github.py \
  --repo TheWisp/lerobot --path .agents/skills/pull-request
```

If your agent does neither, read the `SKILL.md` directly — the path is the
whole instruction. Do not infer a convention from surrounding code instead: a
PR body written without `pull-request` reliably has to be rewritten, which is
the cost this section exists to avoid.

## User agreement required for rule and test changes

**Do not commit any rule or test change without the user's explicit agreement
to that change.** This applies to additions, edits, deletions and reverts,
including changes introduced through an amend, cherry-pick or merge.

- Rules include `AGENTS.md`, other agent instructions, repository skills,
  development policies and configuration that changes required checks.
- Tests include test code, fixtures, snapshots, expected values, tolerances,
  mocks, skips, expected failures and test selection or execution configuration.
- Before seeking agreement, show the concrete proposed changes and explain
  which rule or tested behavior they add or alter. General permission to fix a
  bug, implement a feature or land code is not agreement to change rules or tests.
- A specific user instruction to make and land a particular rule or test change
  authorizes that scope; do not request the same agreement again. Additional
  changes require their own agreement.
- Keep unapproved rule and test changes uncommitted and out of otherwise approved
  commits. Never rewrite expectations merely to make a changed implementation
  pass; changing the intended behavior requires explicit user agreement.

This requirement also applies to changing or removing this rule itself.

## Commit Messages

Commit messages are durable review and handoff documentation, not just labels for
the diff. For every non-trivial change, use an imperative summary followed by a
body that lets a future reviewer understand the decision without reconstructing
the conversation or reverse-engineering the patch. The body must explain:

- the concrete problem or failure mode that motivated the change;
- the behavior or invariant chosen, and why;
- important compatibility implications, tradeoffs, and risks; and
- the verification performed, when it adds useful evidence.

Do not merely restate which files or symbols changed. A subject-only message is
acceptable only for genuinely mechanical, self-explanatory changes.

## Follow-ups and known problems

**GitHub Issues is the single backlog** — bugs and improvements alike,
distinguished by label. Anything with a completion state goes there and is
closed by the PR that fixes it. Use `gh issue list` / `gh issue create`; the
issues are as much a part of this repository as the code.

Do **not** add work to the `TODO.md` files — a markdown checklist cannot close,
assign, or link to the PR that resolves it, which is how one accumulated 209
entries with 22 already shipped. They are being migrated and are meant to
drain: when you pick an entry up, open the issue, **delete the entry**, and
reference the issue number in the commit. Leaving it behind creates two records
of the same work. Don't convert the backlog in bulk; check an entry is still
true first.

### Write the problem, not the plan

An issue's job is to make a problem findable and understood later. State what
goes wrong, what it costs, and the evidence — the file, the measurement, the
observed behaviour. Point at a direction or two if there is a real fork worth
recording, and stop there.

Do **not** ship a task list. A checklist of steps is a design review nobody
attended, written before the work was scheduled, against a codebase that will
have moved by then. Whoever picks it up will know more than you do now; a stale
plan either misleads them or gets silently ignored, and both outcomes make the
issue less trustworthy than if it had only described the problem.

The test: if the issue would still be correct after someone refactors the module
it is about, it is describing a problem. If it would be wrong, it is describing
a solution.

**Title the problem generically; put the specifics in the body.** A title
carrying a measurement — a dimension count, a file count, a duration — dates the
moment the numbers move, and narrows the issue to the one case that was in front
of whoever filed it. _"Action and state are not legible in the data view"_
survives the next robot; _"14 dimensions overlaid in a 36px row"_ was already
wrong for a 48-dim arm, which the renderer handles on a different code path
entirely. The measurements are the evidence and belong in the body, where being
specific costs nothing.

### Label impact and effort at creation

Every issue gets one `impact:` (high/med/low) and one `effort:` (S/M/L) label
when it is opened — not later, in a triage pass that never happens. Priority is
not a third label; it is what falls out of the pair, which is why the two are
kept orthogonal:

```bash
gh issue list --label "impact:high" --label "effort:S"    # what to do next
```

Effort is a guess and should be re-checked when the issue is picked up, not
trusted months on. Add `discussion` when the issue is blocked on a decision
rather than on effort, so it stays out of that query.

What does belong in the repository is documentation rather than work — design
decisions, invariants, and why an approach was rejected. These have no
completion state and must sit next to the code they describe.

When a document describes behaviour that does not exist, annotate it **at the
claim** (`**NOT IMPLEMENTED.** …`) and link the issue. Correcting it silently
removes the evidence of how it survived; a design doc that reads as shipped is
how several defects went unnoticed for months.

## Architecture (`src/lerobot/`)

- **FLASH terminology:** every AI agent must read and follow
  [the terminology skill](.agents/skills/flash-terminology/SKILL.md) before using,
  explaining, or introducing tracking terms in conversation or repository work.
  Consult the [Markdown glossary](src/lerobot/policies/flash/docs/glossary.md)
  for the definitions; read the skill directly even if your agent does not
  automatically discover repository skills.
- **FLASH perception:** [`src/lerobot/gui/static/flash_architecture.html`](src/lerobot/gui/static/flash_architecture.html)
  is the canonical diagram of the running frame path. Update it in the same
  change when altering frame inputs, group evidence, fitting, pose publication,
  or surface growth. Keep it descriptive of code that runs; put proposed
  behavior elsewhere.
  Increment `PIPELINE_VERSION` in `src/lerobot/policies/flash/pipeline_version.py`
  when frame processing, grouping, association, pose estimation or saved display
  evidence changes. The editor uses it to invalidate and rebuild saved demo results;
  file schema and execution-plan versions do not replace this behavior version.
- **`scripts/`** — CLI entry points (`lerobot-train`, `lerobot-eval`, `lerobot-record`, etc.), mapped in `pyproject.toml [project.scripts]`.
- **`configs/`** — Dataclass configs parsed by draccus. `train.py` has `TrainPipelineConfig` (top-level). `policies.py` has `PreTrainedConfig` base. Polymorphism via `draccus.ChoiceRegistry` with `@register_subclass("name")` decorators.
- **`policies/`** — Each policy in its own subdir. All inherit `PreTrainedPolicy` (`nn.Module` + `HubMixin`) from `pretrained.py`. Factory with lazy imports in `factory.py`.
- **`processor/`** — Data transformation pipeline. `ProcessorStep` base with registry. `DataProcessorPipeline` / `PolicyProcessorPipeline` chain steps.
- **`datasets/`** — `LeRobotDataset` (episode-aware sampling + video decoding) and `LeRobotDatasetMetadata`.
- **`envs/`** — `EnvConfig` base in `configs.py`, factory in `factory.py`. Each env subclass defines `gym_kwargs` and `create_envs()`.
- **`robots/`, `motors/`, `cameras/`, `teleoperators/`** — Hardware abstraction layers.
- **`types.py`** and **`configs/types.py`** — Core type aliases and feature type definitions.

## Repository Structure (outside `src/`)

- **`tests/`** — Pytest suite organized by module. Fixtures in `tests/fixtures/`, mocks in `tests/mocks/`. Hardware tests use skip decorators from `tests/utils.py`. E2E tests via `Makefile` write to `tests/outputs/`.
- **`.github/workflows/`** — CI: `quality.yml` (pre-commit), `fast_tests.yml` (base deps, every PR), `full_tests.yml` (all extras + E2E + GPU, post-approval), `latest_deps_tests.yml` (daily lockfile upgrade), `security.yml` (TruffleHog), `release.yml` (PyPI publish on tags).
- **`docs/source/`** — HF documentation (`.mdx` files). Per-policy READMEs, hardware guides, tutorials. Built separately via `docs-requirements.txt` and CI workflows.
- **`examples/`** — End-user tutorials and scripts organized by use case (dataset creation, training, hardware setup).
- **`docker/`** — Dockerfiles for user (`Dockerfile.user`) and CI (`Dockerfile.internal`).
- **`benchmarks/`** — Performance benchmarking scripts.
- **Root files**: `pyproject.toml` (single source of truth for deps, build, tool config), `Makefile` (E2E test targets), `uv.lock`, `CONTRIBUTING.md` & `README.md` (general information).

## Notes

- **Mypy is gradual**: strict only for `lerobot.envs`, `lerobot.configs`, `lerobot.optim`, `lerobot.model`, `lerobot.cameras`, `lerobot.motors`, `lerobot.transport`. Add type annotations when modifying these modules.
- **Optional dependencies**: many policies, envs, and robots are behind extras (e.g., `lerobot[aloha]`). New imports for optional packages must be guarded or lazy. See `pyproject.toml [project.optional-dependencies]`.
- **Video decoding**: datasets can store observations as video files. `LeRobotDataset` handles frame extraction, but tests need ffmpeg installed.
- **Prioritize use of `uv run`** to execute Python commands (not raw `python` or `pip`).
