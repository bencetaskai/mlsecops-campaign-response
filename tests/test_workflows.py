"""Rules the GitHub workflows must keep, checked without running them."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yaml"))
AUDIT = ROOT / ".github" / "workflows" / "audit.yaml"
PINNED_ACTION = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")


@pytest.fixture(scope="module")
def audit() -> dict[str, Any]:
    return yaml.safe_load(AUDIT.read_text(encoding="utf-8"))


def test_audit_covers_every_lockfile(audit: dict[str, Any]) -> None:
    """A lockfile added later (e.g. for another image) must not silently escape the scan."""
    candidates = [*ROOT.glob("requirements*.txt"), *ROOT.glob("docker/**/requirements*.txt")]
    lockfiles = {path.relative_to(ROOT).as_posix() for path in candidates}

    assert len(lockfiles) == 3
    assert set(audit["env"]["LOCKFILES"].split()) == lockfiles


def test_audit_ignored_advisories_have_reasons(audit: dict[str, Any]) -> None:
    ignored = re.findall(r"--ignore-vuln (\S+)", audit["env"]["IGNORED"])
    comments = [line for line in AUDIT.read_text(encoding="utf-8").splitlines() if line.lstrip().startswith("#")]

    assert ignored
    for advisory in ignored:
        assert any(advisory in line for line in comments), advisory


def test_audit_step_pipefail_shell(audit: dict[str, Any]) -> None:
    """Only an explicit bash shell gets -o pipefail; otherwise the tee into the summary hides a failed audit."""
    steps = [step for step in audit["jobs"]["dependency-audit"]["steps"] if "pip-audit" in step.get("run", "")]

    assert len(steps) == 1
    assert steps[0]["shell"] == "bash"


def test_audit_weekly_schedule_present(audit: dict[str, Any]) -> None:
    # PyYAML reads the bare key "on" as the boolean True.
    assert audit[True]["schedule"]


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda path: path.name)
def test_workflow_actions_pinned_to_sha(workflow: Path) -> None:
    """A tag can be moved to other code; a commit SHA cannot."""
    jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
    actions = [step["uses"] for job in jobs.values() for step in job.get("steps", []) if "uses" in step]

    assert actions
    unpinned = [action for action in actions if not PINNED_ACTION.match(action)]
    assert unpinned == []
