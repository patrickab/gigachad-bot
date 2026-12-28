"""Git in the repositories tests make."""

import subprocess


def git(directory, *args: str) -> str:
    """Run git in *directory* as a fixed committer and return what it prints, stripped."""
    return subprocess.run(
        ["git", "-C", str(directory), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
