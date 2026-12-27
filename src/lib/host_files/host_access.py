"""What logins with host access reach outside the file roots: all but credential stores and system runtime folders.

They can already run commands as the host user, so the guard is about not handing out secrets through the file APIs,
not about confinement.
"""

from __future__ import annotations

import os
from pathlib import Path

from config import pi_agent_dir

# Credential stores host access never opens outside the roots.
_SECRET_DIRECTORIES = frozenset({
    ".ssh", ".gnupg", ".secrets", ".aws", ".azure", ".kube", ".docker", ".password-store", ".pki", ".mozilla",
    ".thunderbird",
})
# Credential stores below `~/.config` and `~/.local/share`, matched as `(parent, child)` directory pairs.
_SECRET_SUBDIRECTORIES = frozenset({
    *((".config", name) for name in ("gh", "gcloud", "google-chrome", "chromium", "BraveSoftware", "op", "rclone", "Bitwarden CLI")),
    ("share", "keyrings"),
})
_SECRET_NAMES = frozenset({
    "secrets.env", ".netrc", ".git-credentials", ".pgpass", ".npmrc", ".pypirc",
    ".credentials.json", ".claude.json",
    ".bash_history", ".zsh_history", ".psql_history", ".python_history",
})
_KEY_SUFFIXES = (".pem", ".key", ".kdbx")
# Kernel and service runtime folders; `/var/run` resolves to `/run`.
_SYSTEM_DIRECTORIES = (Path("/proc"), Path("/sys"), Path("/dev"), Path("/run"))
_REMOVABLE_MEDIA = Path("/run/media")
_OMP_SECRET_NAMES = ("agent.db", "models.yml")
# `web-search.json` holds the search providers' API keys.
_PI_SECRET_NAMES = frozenset({"auth.json", "auth.json.lock", "web-search.json"})
# Tokens anywhere below the app's state folder: production's tool server and each preview keep theirs in subfolders.
_GIGACHAD_TOKEN_NAMES = frozenset({"genai-host.token", "pi-gateway.token", "tool-server.json", "factory-grants.json"})


def _is_in_pi_folder(path: Path) -> bool:
    """Whether the resolved *path* lies in a `.pi` folder or in Pi's agent folder, wherever that was moved."""
    return ".pi" in path.parts or path.is_relative_to(pi_agent_dir().resolve())


def is_secret_path(path: Path) -> bool:
    """Whether the resolved *path* is a credential store: SSH/GPG/cloud keys, browser profiles, token files, env files, omp/Pi keys."""
    name = path.name.lower()
    pairs = zip(path.parts, path.parts[1:], strict=False)
    if _SECRET_DIRECTORIES.intersection(path.parts) or _SECRET_SUBDIRECTORIES.intersection(pairs):
        return True
    if name in _SECRET_NAMES or name == ".env" or name.startswith(".env."):
        return True
    if name.endswith(_KEY_SUFFIXES):
        return True
    # Command-line tools keep their logins in hidden folders or files: `~/.codex/auth.json`, `~/.bws-token`
    is_hidden = any(part.startswith(".") for part in path.parts)
    if is_hidden and (name == "auth.json" or name.endswith("token")):
        return True
    # `env.<suffix>`: backups the owner keeps beside the environment file
    is_environment_file = name == "env" or name.startswith("env.")
    if is_environment_file and path.parent.name == "gigachad-bot":
        return True
    if name in _GIGACHAD_TOKEN_NAMES and "gigachad-bot" in path.parts:
        return True
    if name in _PI_SECRET_NAMES and _is_in_pi_folder(path):
        return True
    return ".omp" in path.parts and name.startswith(_OMP_SECRET_NAMES)


def _is_system_path(path: Path) -> bool:
    """Whether the resolved *path* is runtime state of the kernel or a service: process environments, devices, sockets."""
    return any(map(path.is_relative_to, _SYSTEM_DIRECTORIES)) and not path.is_relative_to(_REMOVABLE_MEDIA)


def host_readable(target: Path) -> bool:
    """Whether host access may open the resolved *target* outside the roots: anything but credential stores and system runtime folders.

    What the host user may not read or write, the operating system refuses.
    """
    return not is_secret_path(target) and not _is_system_path(target)


def _is_gitdir_pointer(git_file: Path) -> bool:
    """Whether a `.git` file is a linked worktree's pointer (`gitdir: <clone>/.git/worktrees/<name>`)."""
    try:
        with git_file.open(encoding="utf-8") as handle:
            return handle.read(len("gitdir:")) == "gitdir:"
    except (OSError, UnicodeDecodeError):
        return False


def linked_worktree_of(target: Path) -> Path | None:
    """The linked git worktree holding *target*: the nearest directory with a `.git` marker, when that marker points at a clone."""
    for directory in (target, *target.parents):
        marker = directory / ".git"
        if marker.exists():
            return directory if marker.is_file() and _is_gitdir_pointer(marker) else None
    return None


def list_directories(path: str) -> tuple[Path, list[str]]:
    """Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included.

    - Used to pick a new root, so it browses the whole host, not only registered roots
    - Raises NotADirectoryError for a missing or non-directory path, PermissionError when unreadable
    """
    directory = Path(path).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(path)
    with os.scandir(directory) as entries:
        names = [entry.name for entry in entries if entry.is_dir()]
    return directory, sorted(names, key=str.casefold)
