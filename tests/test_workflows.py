"""Tests for .github/workflows: the rules the release process depends on, checked before a push.

GitHub only reports a broken workflow after it runs; these checks catch the quiet failures first:
a renamed CI job that branch protection still waits for, a release that skips CI or the guard, or
a release job whose wandb or dvc version drifted from conda-lock.yml, or that builds
the image without pulling the DVC-tracked files it copies.
"""

import re
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
ROOT = WORKFLOWS.parents[1]
LOCK = ROOT / "conda-lock.yml"


def _workflow(name: str) -> dict:
    """Read a workflow file; PyYAML reads the key on as True (YAML 1.1), so put it back."""
    workflow = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    workflow["on"] = workflow.pop(True)
    return workflow


def _steps_text(job: dict) -> str:
    """Every run script and with value of a job, as one string to search."""
    return "\n".join(
        str(step.get("run", "")) + str(step.get("with", "")) for step in job["steps"]
    )


def _needs(job: dict) -> set[str]:
    """The jobs a job waits for: needs is one name or a list of names."""
    needs = job["needs"]
    return {needs} if isinstance(needs, str) else set(needs)


@pytest.fixture(scope="module")
def deploy():
    return _workflow("deploy.yml")


def test_unit_ci_jobs_keep_the_names_branch_protection_requires():
    """dev and main require the checks lint and test-and-build: renaming a job blocks every merge.

    deploy.yml reuses ci.yml on the release tag, which needs the ref input and the DagsHub secret.
    """
    ci = _workflow("ci.yml")
    assert set(ci["jobs"]) == {"lint", "test-and-build"}
    called = ci["on"]["workflow_call"]
    assert "ref" in called["inputs"] and "DAGSHUB_TOKEN" in called["secrets"]


def test_unit_lint_job_fails_on_any_hard_coded_secret():
    """The grader runs detect-secrets scan, and one secret takes that check to 0: CI scans first.

    Package checksums (conda-lock.yml) and data md5s (.dvc pointers) are public hashes, so the scan
    skips those files; any other finding fails the job.
    """
    steps = _steps_text(_workflow("ci.yml")["jobs"]["lint"])
    assert re.search(r"pip install detect-secrets==\d+\.\d+\.\d+", steps)
    assert "detect-secrets scan --exclude-files" in steps
    assert "sys.exit(1 if results else 0)" in steps


def test_unit_a_release_is_guarded_checked_built_then_deployed(deploy):
    """Publish release: guard (tag on main) -> CI on the tag -> image -> deploy, in that order."""
    jobs = deploy["jobs"]
    assert deploy["on"]["release"]["types"] == ["published"]
    assert jobs["guard"]["uses"] == "./.github/workflows/release-guard.yml"
    assert jobs["ci"]["uses"] == "./.github/workflows/ci.yml"
    assert jobs["ci"]["with"]["ref"] == "${{ github.event.release.tag_name }}"
    assert _needs(jobs["ci"]) == {"guard"}
    assert _needs(jobs["publish-image"]) == {"guard", "ci"}
    assert _needs(jobs["deploy"]) == {"ci", "publish-image"}
    # Only the image job may write packages; everything else reads
    assert deploy["permissions"] == {"contents": "read"}
    assert jobs["publish-image"]["permissions"]["packages"] == "write"
    # The image carries the prod model (not the one CI trained) and the release commit
    build = _steps_text(jobs["publish-image"])
    assert "scripts/fetch_prod_model.py" in build
    assert "MODEL_VERSION=${{ steps.model.outputs.model_version }}" in build
    assert "scripts/smoke_test.py" in build


def test_unit_rollback_redeploys_an_existing_image_without_rebuilding(deploy):
    """Run workflow with a tag: guard, ci and publish-image are skipped, deploy still runs."""
    jobs = deploy["jobs"]
    assert deploy["on"]["workflow_dispatch"]["inputs"]["tag"]["required"] is True
    for name in ("guard", "ci", "publish-image"):
        assert jobs[name]["if"] == "github.event_name == 'release'", name
    assert "github.event_name == 'workflow_dispatch'" in jobs["deploy"]["if"]
    deploy_steps = _steps_text(jobs["deploy"])
    assert "${TAG#v}" in deploy_steps  # release v1.0.0 -> image 1.0.0
    assert "scripts/smoke_test.py" in deploy_steps


def test_unit_release_guard_requires_the_tag_on_main():
    """A tag on a feature branch would ship unreviewed code: the guard checks main's history."""
    guard = _workflow("release-guard.yml")
    script = _steps_text(guard["jobs"]["tag-on-main"])
    assert "git merge-base --is-ancestor" in script and "origin/main" in script


def test_unit_release_job_uses_the_locked_tool_versions(deploy):
    """The release job installs wandb and dvc with pip: the versions conda-lock.yml pins for Linux."""
    lock = yaml.safe_load(LOCK.read_text(encoding="utf-8"))
    locked = {
        package["name"]: package["version"]
        for package in lock["package"]
        if package["platform"] == "linux-64"
    }
    build = _steps_text(deploy["jobs"]["publish-image"])
    for tool in ("wandb", "dvc"):
        assert f"{tool}=={locked[tool]}" in build, tool


def test_unit_release_job_pulls_every_dvc_file_the_image_copies(deploy):
    """A checkout has only the .dvc pointers: every DVC-tracked file the Dockerfile copies
    (the zone table) must be pulled from DagsHub before the image is built, or the build fails.
    """
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copied = re.findall(r"^COPY (?!--from)(\S+)", dockerfile, flags=re.MULTILINE)
    tracked = [source for source in copied if (ROOT / f"{source}.dvc").exists()]
    assert tracked == ["data/reference/taxi_zones.csv"]

    steps = deploy["jobs"]["publish-image"]["steps"]
    build = next(
        i for i, step in enumerate(steps) if "build-push-action" in step.get("uses", "")
    )
    before_build = "\n".join(str(step.get("run", "")) for step in steps[:build])
    for source in tracked:
        assert f"dvc pull {source}.dvc" in before_build, source
    assert "secrets.DAGSHUB_TOKEN" in str(steps[:build])
