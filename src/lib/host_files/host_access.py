"""What logins with host access reach outside the file roots: all but credential stores and system runtime folders.

This keeps secrets out of the file APIs. It confines nobody: such logins can run commands as the host user.
"""

from __future__ import annotations

import os
from pathlib import Path

from config import pi_agent_dir

_SECRET_DIRECTORIES = frozenset({
    ".ssh", ".gnupg", ".secrets", ".aws", ".azure", ".kube", ".docker", ".password-store", ".pki", ".mozilla",
    ".thunderbird",
})
# `(parent, child)` folders below `~/.config` and `~/.local/share`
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
# `/var/run` resolves to `/run`
_SYSTEM_DIRECTORIES = (Path("/proc"), Path("/sys"), Path("/dev"), Path("/run"))
_REMOVABLE_MEDIA = Path("/run/media")
_OMP_SECRET_NAMES = ("agent.db", "models.yml")
# `web-search.json` holds the search providers' API keys
_PI_SECRET_NAMES = frozenset({"auth.json", "auth.json.lock", "web-search.json"})
# Matched at any depth of the app's state folder: production's tool server and each preview use subfolders
_GIGACHAD_TOKEN_NAMES = frozenset({"genai-host.token", "pi-gateway.token", "tool-server.json", "factory-grants.json"})


def _is_in_pi_folder(path: Path) -> bool:
    return ".pi" in path.parts or path.is_relative_to(pi_agent_dir().resolve())


def is_secret_path(path: Path) -> bool:
    """Whether the resolved *path* holds credentials: keys, tokens, browser profiles, environment files or shell histories."""
    name = path.name.lower()
    pairs = zip(path.parts, path.parts[1:], strict=False)
    if _SECRET_DIRECTORIES.intersection(path.parts) or _SECRET_SUBDIRECTORIES.intersection(pairs):
        return True
    if name in _SECRET_NAMES or name == ".env" or name.startswith(".env."):
        return True
    if name.endswith(_KEY_SUFFIXES):
        return True
    # Logins of command-line tools: `~/.codex/auth.json`, `~/.bws-token`
    is_hidden = any(part.startswith(".") for part in path.parts)
    if is_hidden and (name == "auth.json" or name.endswith("token")):
        return True
    # `env.<suffix>` are the owner's backups of the environment file
    is_environment_file = name == "env" or name.startswith("env.")
    if is_environment_file and path.parent.name == "gigachad-bot":
        return True
    if name in _GIGACHAD_TOKEN_NAMES and "gigachad-bot" in path.parts:
        return True
    if name in _PI_SECRET_NAMES and _is_in_pi_folder(path):
        return True
    return ".omp" in path.parts and name.startswith(_OMP_SECRET_NAMES)


def _is_system_path(path: Path) -> bool:
    return any(map(path.is_relative_to, _SYSTEM_DIRECTORIES)) and not path.is_relative_to(_REMOVABLE_MEDIA)


def host_readable(target: Path) -> bool:
    """Whether host access may open the resolved *target* outside the roots."""
    return not is_secret_path(target) and not _is_system_path(target)


def _is_gitdir_pointer(git_file: Path) -> bool:
    try:
        with git_file.open(encoding="utf-8") as handle:
            return handle.read(len("gitdir:")) == "gitdir:"
    except (OSError, UnicodeDecodeError):
        return False


def worktree_or_submodule_of(target: Path) -> Path | None:
    """The linked git worktree or submodule that holds *target*, None in a clone or outside git."""
    for directory in (target, *target.parents):
        marker = directory / ".git"
        if marker.exists():
            return directory if marker.is_file() and _is_gitdir_pointer(marker) else None
    return None


def list_directories(path: str) -> tuple[Path, list[str]]:
    """The resolved *path* anywhere on the host, `~` expanded, and the names of its subdirectories, hidden ones included."""
    directory = Path(path).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(path)
    with os.scandir(directory) as entries:
        names = [entry.name for entry in entries if entry.is_dir()]
    return directory, sorted(names, key=str.casefold)
