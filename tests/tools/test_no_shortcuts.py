"""No comment may mark a known shortcut: `tools/check_no_shortcuts.py` finds one in any tracked or unignored text file,
and `poe no-shortcuts` (in `poe check`) fails on it, naming the file and line.

Every comment here is built from its parts at run time, so no file of this project holds one for the scan to find.
"""

import importlib.util
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.tooling

ROOT = Path(__file__).resolve().parents[2]
WORDS = ("short" + "cut", "pony" + "tail")


def _load():
    spec = importlib.util.spec_from_file_location("check_no_shortcuts", ROOT / "tools" / "check_no_shortcuts.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checker = _load()


def comment(marker: str, word: str, space: str = " ") -> str:
    return f"x = 1  {marker}{space}{word}: a known limit\n"


def test_the_project_has_no_shortcut_comment():
    found = checker.find_shortcuts(ROOT)
    if found is None:
        pytest.skip("the project is not a git checkout")
    assert found == []


@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("marker", ["#", "//", "/*", "--"])
@pytest.mark.parametrize("space", ["", " ", "   "])
def test_a_comment_marking_a_shortcut_is_reported_with_its_file_and_line(git_repo, word, marker, space):
    git_repo.commit("chore: code", {"src/code.py": "y = 2\n" + comment(marker, word, space)})
    [found] = checker.find_shortcuts(git_repo.path)
    assert found.startswith("src/code.py:2: ")
    assert word in found


def test_the_word_is_found_in_any_case():
    assert checker.MARKED.search("# " + "Short" + "cut: x")


@pytest.mark.parametrize(
    "text",
    [
        "the word " + WORDS[0] + ": in prose\n",  # no comment marker before it
        "# a " + WORDS[0] + " is a shorter route\n",  # no colon after it
        "# " + WORDS[1] + " mode\n",
        "x = 1  # nothing to see\n",
    ],
)
def test_prose_and_other_comments_are_left_alone(git_repo, text):
    git_repo.commit("chore: code", {"src/code.py": text})
    assert checker.find_shortcuts(git_repo.path) == []


def test_a_new_unstaged_file_counts_and_an_ignored_one_does_not(git_repo):
    git_repo.commit("chore: start", {".gitignore": "target/\n"})
    git_repo.write("target/build.rs", comment("//", WORDS[0]))
    assert checker.find_shortcuts(git_repo.path) == []
    git_repo.write("new.rs", comment("//", WORDS[0]))
    assert checker.find_shortcuts(git_repo.path) == [f"new.rs:1: {comment('//', WORDS[0]).strip()}"]


def test_a_file_that_is_not_text_or_was_deleted_is_skipped(git_repo):
    (git_repo.path / "image.bin").write_bytes(b"\xff\xfe# " + WORDS[0].encode() + b": x\n")
    git_repo.commit("chore: files", {"gone.py": comment("#", WORDS[0])})
    (git_repo.path / "gone.py").unlink()
    assert checker.find_shortcuts(git_repo.path) == []


def test_outside_a_git_checkout_the_files_cannot_be_listed(tmp_path, capsys):
    assert checker.find_shortcuts(tmp_path) is None
    assert checker.main([str(tmp_path)]) == 1
    assert "git cannot list" in capsys.readouterr().err


# the gate: the poe task fails on a planted comment and passes without ---------------------------------------------


@pytest.fixture(scope="module")
def command() -> list[str]:
    result = subprocess.run(
        [sys.executable, "-m", "poethepoet", "--dry-run", "no-shortcuts"],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    [line] = [line for line in (result.stdout + result.stderr).splitlines() if line.startswith("Poe => ")]
    return shlex.split(line.removeprefix("Poe => "))


def run_gate(git_repo, command, files: dict[str, str]) -> tuple[int, str]:
    """Copy the tool into a repository holding `files` and run the task's command there: (exit code, output)."""
    tool = (ROOT / "tools" / "check_no_shortcuts.py").read_text(encoding="utf-8")
    git_repo.commit("chore: code", {"tools/check_no_shortcuts.py": tool, **files})
    result = subprocess.run(
        command, cwd=git_repo.path, env=git_repo.env, capture_output=True, encoding="utf-8", check=False
    )
    return result.returncode, result.stdout + result.stderr


@pytest.mark.gate
@pytest.mark.control
def test_without_a_shortcut_comment_the_gate_passes(git_repo, command):
    code, output = run_gate(git_repo, command, {"src/lib.rs": "// a plain comment\n"})
    assert code == 0, output


@pytest.mark.gate
def test_a_shortcut_comment_fails_the_gate_naming_the_file_and_line(git_repo, command):
    code, output = run_gate(git_repo, command, {"crates/core/lib.rs": "fn f() {}\n" + comment("//", WORDS[0])})
    assert code != 0, output
    assert "crates/core/lib.rs:2:" in output
