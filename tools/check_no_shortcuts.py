"""Fail on a comment that marks a known shortcut: nothing known to be broken or partial goes into the code.

A line in a tracked or untracked-but-not-ignored text file fails when a comment marker (`#`, `//`, `/*` or `--`),
optionally followed by spaces, is directly followed by the word `shortcut` or `ponytail` and a colon. A gap is closed;
a limit is stated as a plain fact in the module's or function's docstring or in docs/; a gap too big to close now is
written in docs/ with the limit and when to upgrade. Run by hand with `python tools/check_no_shortcuts.py [ROOT]` (ROOT
defaults to the current folder); `poe check` runs it.

Interface:
    find_shortcuts(root) -> `path:line: text` for each such comment, in file order; None when git cannot list the files
    main(argv)           -> exit code: 0 clean, 1 comments found or the files could not be listed (said on stderr)

The files are listed by git (`git ls-files`, so ignored folders such as `target/` and `.venv/` are not scanned); a file
that is not UTF-8 text is skipped.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

# the marker words are split here so this file does not hold what it looks for
MARKED = re.compile(r"(//|#|/\*|--)\s*(short" + r"cut|pony" + r"tail):", re.IGNORECASE)


def find_shortcuts(root: Path) -> list[str] | None:
    """Every line under `root` (a git checkout) that holds a shortcut comment, as `path:line: text`."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],  # noqa: S607  git is on the PATH
        cwd=root,
        capture_output=True,
        check=False,
    )
    if listed.returncode:
        return None
    found = []
    for name in sorted(set(listed.stdout.decode("utf-8", "surrogateescape").split("\0")) - {""}):
        try:
            text = (Path(root) / name).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):  # deleted since listed, a directory (submodule), or not text
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if MARKED.search(line):
                found.append(f"{name}:{number}: {line.strip()}")
    return found


def main(argv: list[str] | None = None) -> int:
    """Check the folder given (default: the current one); see the module docstring."""
    parser = argparse.ArgumentParser(description="Fail on a shortcut comment in the project's files.")
    parser.add_argument("root", nargs="?", default=".", type=Path, help="the git checkout to scan (default: here)")
    root = parser.parse_args(argv).root
    found = find_shortcuts(root)
    if found is None:
        print(f"check_no_shortcuts: git cannot list the files of {root}", file=sys.stderr)
        return 1
    for line in found:
        print(line, file=sys.stderr)
    if found:
        print(
            "check_no_shortcuts: fix the gap, state the limit in a docstring or in docs/, or write the open item in "
            "docs/; no shortcut comment stays in code",
            file=sys.stderr,
        )
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
