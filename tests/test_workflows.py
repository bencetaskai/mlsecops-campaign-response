"""Rules the GitHub workflows must keep, checked without running them."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yaml"))
AUDIT = ROOT / ".github" / "workflows" / "audit.yaml"
DOCKER = ROOT / ".github" / "workflows" / "docker.yaml"
VEX = ROOT / "security" / "openvex.json"
PINNED_ACTION = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")
PINNED_IMAGE = re.compile(r"^[\w./-]+:[\w.-]+@sha256:[0-9a-f]{64}$")
# The five justifications the OpenVEX spec allows for not_affected.
VEX_JUSTIFICATIONS = {
    "component_not_present",
    "vulnerable_code_not_present",
    "vulnerable_code_not_in_execute_path",
    "vulnerable_code_cannot_be_controlled_by_adversary",
    "inline_mitigations_already_exist",
}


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


@pytest.fixture(scope="module")
def docker_steps() -> list[dict[str, Any]]:
    workflow = yaml.safe_load(DOCKER.read_text(encoding="utf-8"))
    return workflow["jobs"]["docker-build"]["steps"]


def _step_index(steps: list[dict[str, Any]], name: str) -> int:
    return next(index for index, step in enumerate(steps) if step.get("name") == name)


def _trivy_step(steps: list[dict[str, Any]]) -> dict[str, Any]:
    scans = [step for step in steps if "$TRIVY_IMAGE" in step.get("run", "")]
    assert len(scans) == 1
    return scans[0]


def test_trivy_scans_every_dockerfile(docker_steps: list[dict[str, Any]]) -> None:
    """A Dockerfile added later (e.g. for another service) must not ship unscanned."""
    loaded = [step["with"] for step in docker_steps if step.get("with", {}).get("load")]
    dockerfiles = {path.relative_to(ROOT).as_posix() for path in (ROOT / "docker").glob("*.Dockerfile")}
    # A ${{ ... }} expression has spaces inside; collapse each one so only the separators between images remain.
    scanned = re.sub(r"\$\{\{.*?\}\}", "x", _trivy_step(docker_steps)["env"]["IMAGES"]).split()

    assert len(dockerfiles) == 2
    assert {build["file"] for build in loaded} == dockerfiles
    assert len(scanned) == len(loaded)


def test_trivy_image_pinned_to_digest() -> None:
    workflow = yaml.safe_load(DOCKER.read_text(encoding="utf-8"))

    assert PINNED_IMAGE.match(workflow["env"]["TRIVY_IMAGE"])


def test_trivy_gate_runs_before_push(docker_steps: list[dict[str, Any]]) -> None:
    scan = docker_steps.index(_trivy_step(docker_steps))

    assert scan < _step_index(docker_steps, "Log in to GHCR")
    assert scan < _step_index(docker_steps, "Push")


def test_trivy_step_pipefail_shell(docker_steps: list[dict[str, Any]]) -> None:
    """Only an explicit bash shell gets -o pipefail; otherwise the tee into the summary hides a failed scan."""
    assert _trivy_step(docker_steps)["shell"] == "bash"


def test_vex_not_affected_has_reason() -> None:
    """An accepted finding without a standard justification and a reason in words is an unexplained ignore."""
    statements = json.loads(VEX.read_text(encoding="utf-8"))["statements"]
    not_affected = [statement for statement in statements if statement["status"] == "not_affected"]

    assert not_affected
    for statement in not_affected:
        assert statement["justification"] in VEX_JUSTIFICATIONS
        assert statement["impact_statement"].strip()
