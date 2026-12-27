# `src/lib/foundation/git.py`

The common way to run git commands, with a timeout and one error type, and to snapshot a folder's files as a tree.

Consumes:
- The `git` executable and the inherited environment
- The `.git` markers on disk, read directly to notice that a folder's repository changed
- The performance recorder, for the duration of each git command

Provides:
- Command output as text, with a failed command, a timeout and an OS error turned into one error carrying the message
- Output that is not UTF-8 raises `UnicodeDecodeError`, unless the caller names another way to decode it
- Reading status or diffs neither locks nor rewrites a checkout's index, so an agent's commit at that moment does not fail on it
- A tree of a work tree's files as they are, uncommitted and untracked ones included, leaving out untracked nested repositories at any depth
- A yes/no probe for commands that may fail
- The top of a work tree, and the primary checkout that all worktrees of a repository share
- The primary checkout from memory, without a git process while the folder still belongs to the same git dir
- A `child.git` performance record per command, named by the subcommand alone

Invariants:
- Git runs with `LC_ALL=C`; callers match its English error texts
- A snapshot stages on a scratch copy of the index, so the folder's own index and files stay untouched, and runs no repository hook
- A remembered checkout is used only while the folder exists, its nearest `.git` names the same git dir and that dir has a `HEAD`
- A performance record holds no argument or path: a new global git option that takes a separate value must be listed, else its value becomes the recorded name

State:
- Remembered primary checkouts per folder, in the memory of each worker process, never evicted

Facts:
- A nested repository without a commit makes `git add` fail and one with a commit is staged as a gitlink, hence the snapshot excludes them by literal pathspec
- The snapshot lists untracked files without `--directory`, which would hide a repository inside an untracked folder, and reads the list as bytes, since text mode turns a carriage return in a path into a newline
- The copied index keeps its file time, which spares git from reading every unchanged file
- The snapshot's listing, staging and tree writing have no time limit, for large folders
- Leaving the index alone takes both an environment variable (for `git status`) and a setting (for `git diff`): each command ignores the other's
- The default timeout is 10 seconds, so network operations must pass a longer one
- Naming a decoding for bytes output turns it into text, as `subprocess` does
- The raw runner raises subprocess errors; the text variant and the snapshot convert them to `GitError`, except that the snapshot's index copy can raise `OSError`
- The probes answer None or False for any `GitError`, a timeout included, not only outside a repository
- For that reason a None from git is never remembered; a folder with no `.git` above it answers None without git
- Remembered answers do not notice an edited `core.bare` or `core.worktree`
- A bare clone or separate git directory has no primary checkout; the work tree's own top is returned
- With `check=False` a non-zero exit is recorded as `ok`

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imports

- [`src/lib/foundation/perf.py`](perf.py.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`src/backend/routes/factory.py`](../../backend/routes/factory.py.md)
- [`src/backend/routes/file_git.py`](../../backend/routes/file_git.py.md)
- [`src/backend/routes/file_roots.py`](../../backend/routes/file_roots.py.md)
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/content/architecture_workspace.py`](../content/architecture_workspace.py.md)
- [`src/lib/factory_client/factory_task_code.py`](../factory_client/factory_task_code.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/factory_client/mounted_repositories.py`](../factory_client/mounted_repositories.py.md)
- [`src/lib/foundation/git_worktree.py`](git_worktree.py.md)
- [`src/lib/foundation/heavy_jobs.py`](heavy_jobs.py.md)
- [`src/lib/host_files/checkout_watch.py`](../host_files/checkout_watch.py.md)
- [`src/lib/host_files/file_roots.py`](../host_files/file_roots.py.md)
- [`src/lib/host_files/git_diff.py`](../host_files/git_diff.py.md)
- [`src/lib/previews/app_slots.py`](../previews/app_slots.py.md)
- [`src/lib/previews/factory_preview.py`](../previews/factory_preview.py.md)
- [`src/lib/previews/preview_plans.py`](../previews/preview_plans.py.md)
- [`src/lib/threads/spare_threads.py`](../threads/spare_threads.py.md)
- [`src/lib/threads/thread_workspaces.py`](../threads/thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../threads/workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GitError`](#interface-GitError) | class | ×12 | ×26 | A git command failed, with git's own message (or the timeout/OS error). | `src/lib/foundation/git.py:67-68` |
| [`git_text`](#interface-git_text) | function | ×9 | ×22 | Stdout of ``git -C directory *args``, *errors* as in `run_git`. Any failure raises GitError with git's stderr (else… | `src/lib/foundation/git.py:71-84` |
| [`run_git`](#interface-run_git) | function | ×6 | ×9 | Run ``git -C directory *args`` with `LC_ALL=C`, *env* added over the inherited environment, *stdin* as its input. | `src/lib/foundation/git.py:45-64` |
| [`main_checkout`](#interface-main_checkout) | function | ×4 | ×6 | The primary checkout of the repository whose work tree holds *directory*, None outside a work tree. | `src/lib/foundation/git.py:129-141` |
| [`remembered_main_checkout`](#interface-remembered_main_checkout) | function | ×4 | ×4 | `main_checkout`, which asks git again only when *directory* belongs to another git dir than at its last answer. | `src/lib/foundation/git.py:148-173` |
| [`git_ok`](#interface-git_ok) | function | ×3 | ×4 | Whether ``git -C directory *args`` succeeds, e.g. a ``rev-parse --verify`` probe. | `src/lib/foundation/git.py:120-126` |
| [`repository_top`](#interface-repository_top) | function | ×2 | ×4 | The top of the work tree holding *directory*, None outside one. | `src/lib/foundation/git.py:187-192` |
| [`snapshot_tree`](#interface-snapshot_tree) | function | ×2 | ×2 | Tree of the work tree *folder*'s files as they are, uncommitted and untracked ones included. | `src/lib/foundation/git.py:87-104` |
| [`DEFAULT_TIMEOUT_SECONDS`](#interface-DEFAULT_TIMEOUT_SECONDS) | constant | ×1 | ×1 |  | `src/lib/foundation/git.py:25` |

<a id="interface-GitError"></a>

**`GitError`** · `src/lib/foundation/git.py:67-68` · class · ×12 files · ×26 uses

```python
class GitError(RuntimeError)
```

A git command failed, with git's own message (or the timeout/OS error).

<a id="interface-git_text"></a>

**`git_text`** · `src/lib/foundation/git.py:71-84` · function · ×9 files · ×22 uses

```python
def git_text(
    directory: Path,
    *args: str,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    env: Mapping[str, str] | None = None,
    errors: str | None = None,
) -> str
```

Stdout of ``git -C directory *args``, *errors* as in `run_git`. Any failure raises GitError with git's stderr (else stdout).

<a id="interface-run_git"></a>

**`run_git`** · `src/lib/foundation/git.py:45-64` · function · ×6 files · ×9 uses

```python
def run_git(
    directory: Path,
    *args: str,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    text: bool = True,
    check: bool = True,
    env: Mapping[str, str] | None = None,
    errors: str | None = None,
    stdin: str | None = None,
) -> subprocess.CompletedProcess
```

Run ``git -C directory *args`` with `LC_ALL=C`, *env* added over the inherited environment, *stdin* as its input.

*errors* is how text output that is not UTF-8 is decoded, as for `bytes.decode`: by default it raises.

<a id="interface-main_checkout"></a>

**`main_checkout`** · `src/lib/foundation/git.py:129-141` · function · ×4 files · ×6 uses

```python
def main_checkout(directory: Path) -> Path | None
```

The primary checkout of the repository whose work tree holds *directory*, None outside a work tree.

- A linked worktree maps to the clone it branched off, so every worktree of a repository shares one answer
- A repository without a `.git` folder (bare clone, separate git dir) has no primary checkout: its own top answers

<a id="interface-remembered_main_checkout"></a>

**`remembered_main_checkout`** · `src/lib/foundation/git.py:148-173` · function · ×4 files · ×4 uses

```python
def remembered_main_checkout(directory: Path) -> Path | None
```

`main_checkout`, which asks git again only when *directory* belongs to another git dir than at its last answer.

- Failures are not remembered: a timeout must not hide a repository until the worker restarts
- An edited `core.bare` or `core.worktree` goes unnoticed

<a id="interface-git_ok"></a>

**`git_ok`** · `src/lib/foundation/git.py:120-126` · function · ×3 files · ×4 uses

```python
def git_ok(directory: Path, *args: str) -> bool
```

Whether ``git -C directory *args`` succeeds, e.g. a ``rev-parse --verify`` probe.

<a id="interface-repository_top"></a>

**`repository_top`** · `src/lib/foundation/git.py:187-192` · function · ×2 files · ×4 uses

```python
def repository_top(directory: Path) -> Path | None
```

The top of the work tree holding *directory*, None outside one.

<a id="interface-snapshot_tree"></a>

**`snapshot_tree`** · `src/lib/foundation/git.py:87-104` · function · ×2 files · ×2 uses

```python
def snapshot_tree(folder: Path) -> str
```

Tree of the work tree *folder*'s files as they are, uncommitted and untracked ones included.

- Staged in a scratch copy of the index: the folder's own index and files stay untouched, no repository hook runs
- Untracked nested repositories are left out: git refuses one without a commit and stages one with a commit as a gitlink
- Any git failure raises GitError

<a id="interface-DEFAULT_TIMEOUT_SECONDS"></a>

**`DEFAULT_TIMEOUT_SECONDS`** · `src/lib/foundation/git.py:25` · constant · ×1 files · ×1 uses

```python
DEFAULT_TIMEOUT_SECONDS
```
