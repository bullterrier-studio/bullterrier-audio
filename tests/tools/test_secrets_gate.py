"""The secrets gate can fail: `poe secrets` (gitleaks over the staged changes, in `poe check` and the commit hook)
rejects a staged file that holds a key, names that file, and passes when no key is staged.

An architecture test of the tooling: its subject is the `secrets` task in pyproject.toml, so it runs that task's
command, as poe prints it, in a throwaway repository with the project's `mise.toml` (which pins gitleaks). The fake AWS
access key is built here at run time, so no file of this project, and no scan of it, ever holds one.
"""

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

ROOT = Path(__file__).resolve().parents[2]
# "AKIA" and 16 characters of [A-Z2-7], the shape of an AWS access key id, joined here so the source holds no key
FAKE_KEY = "AKIA" + "QYVRZKXMJTWNHDPB"


@pytest.fixture(scope="module")
def command() -> list[str]:
    result = subprocess.run(
        [sys.executable, "-m", "poethepoet", "--dry-run", "secrets"],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    [line] = [line for line in (result.stdout + result.stderr).splitlines() if line.startswith("Poe => ")]
    return shlex.split(line.removeprefix("Poe => "))


def secrets_gate(git_repo, command, files: dict[str, str]) -> tuple[int, str]:
    """Stage `files` in a repository with the project's mise.toml and run the task's command: (exit code, output)."""
    shutil.copy(ROOT / "mise.toml", git_repo.path)
    for name, text in files.items():
        git_repo.write(name, text)
    git_repo.git("add", "--all")
    env = {**git_repo.env, "MISE_TRUSTED_CONFIG_PATHS": str(git_repo.path)}
    result = subprocess.run(command, cwd=git_repo.path, env=env, capture_output=True, encoding="utf-8", check=False)
    return result.returncode, result.stdout + result.stderr


def test_without_a_key_the_gate_passes(git_repo, command):
    assert shutil.which("mise"), "mise must be installed to run the secrets gate"
    code, output = secrets_gate(git_repo, command, {"settings.txt": "region = eu-west-1\n"})
    assert code == 0, output


def test_a_staged_key_fails_the_gate_naming_the_file_and_never_printing_the_key(git_repo, command):
    code, output = secrets_gate(git_repo, command, {"config/deploy.env": f"AWS_ACCESS_KEY_ID={FAKE_KEY}\n"})
    assert code != 0, output
    assert "config/deploy.env" in output
    assert FAKE_KEY not in output  # --redact
