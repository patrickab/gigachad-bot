# `src/lib/foundation/git_worktree.py`

Clones git repositories and lists, creates and removes their worktrees and branches.

It serves the backend's git and file routes, thread workspaces and the factory task code view. A worktree is a second checkout of a clone on its own branch.

Consumes:
- git, and the records under a clone's `.git/worktrees`
- `GIGACHAD_WORKTREES_DIR` for another worktree root
- The agent factory's replace refs under `refs/factory/landed/`, by which a landed commit also has the landed branch as a parent

Provides:
- Clone, worktree and branch operations, and how a worktree differs from a base branch
- A clone's branches, default and base branch and worktrees in one overview, with fewer git calls than asking one by one
- The linked worktree of given clones that holds a path, confirmed without a process from its `.git` file and the clone's record naming each other; a miss does not rule a worktree out
- Which branches still hold work their target lacks: a branch landed as one squashed commit or under a landed ref of the factory counts as merged, a vanished target or uncertainty as unmerged
- The `git merge` command an agent is told to run, with the variable naming the factory's replace refs set: its shell lacks it and would report conflicts the factory has not
- The base branch of new work: `dev` when it exists, else the default branch, else the first known one
- Refusals as `WorktreeError`, `WorktreeDirty` and `BranchNotMerged`; removing or deleting with lost work needs `force`

Invariants:
- Clones live in `~/git/<repository>`; worktrees made here in `<worktree root>/<repository>/<name>`, by default under `~/git/worktrees`
- Creating a worktree or cloning refuses an existing branch or folder instead of reusing it
- The variable naming the factory's replace refs must stay equal to the one the factory's commands set

State:
- An in-process cache of whether merging a given commit would change a given target commit

Facts:
- In this module only the unmerged-work look runs git with the factory's replace refs: `delete_branch` and the ahead and behind counts run git without them
- `create_worktree` first fetches and fast-forwards the local base branch, also in the checkout that holds it; `default_worktree` fetches nothing
- `WorktreeDirty` and `BranchNotMerged` are recognised by the text of git's error message
- SSH skips `/etc/ssh`, because in the service's user namespace ssh rejects those files; a set `GIT_SSH_COMMAND` wins
- The linked worktree paths are read from git's records without starting a process
- The factory places its worktrees beside the checkout (`factory_worktrees_folder`), not under this module's root

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imports

- [`src/lib/foundation/git.py`](git.py.md)

## Imported by

- [`src/backend/routes/file_git.py`](../../backend/routes/file_git.py.md)
- [`src/backend/routes/file_roots.py`](../../backend/routes/file_roots.py.md)
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/lib/factory_client/factory_task_code.py`](../factory_client/factory_task_code.py.md)
- [`src/lib/host_files/file_roots.py`](../host_files/file_roots.py.md)
- [`src/lib/threads/thread_workspaces.py`](../threads/thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../threads/workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LANDED_HISTORY_MERGE`](#interface-LANDED_HISTORY_MERGE) | constant | ×2 | ×2 |  | `src/lib/foundation/git_worktree.py:34` |
| [`branches_with_unmerged_work`](#interface-branches_with_unmerged_work) | function | ×1 | ×2 | Those of *branches* (each with its target branch) that hold work their target lacks, uncommitted files included. | `src/lib/foundation/git_worktree.py:235-252` |
| [`list_worktrees`](#interface-list_worktrees) | function | ×1 | ×1 | The clone first, then its worktrees by path. Missing and prunable worktrees are skipped. | `src/lib/foundation/git_worktree.py:103-118` |
| [`BranchNotMerged`](#interface-BranchNotMerged) | class | ×0 | ×0 | The branch has commits no other branch holds, deleting it needs `force`. | `src/lib/foundation/git_worktree.py:53-54` |
| [`CLONES_HOME`](#interface-CLONES_HOME) | constant | ×0 | ×0 |  | `src/lib/foundation/git_worktree.py:24` |
| [`CloneOverview`](#interface-CloneOverview) | class | ×0 | ×0 | A clone's branches and worktrees. *compared_base* is *default_base* when that is a local branch. | `src/lib/foundation/git_worktree.py:67-74` |
| [`PREFERRED_BASE_BRANCH`](#interface-PREFERRED_BASE_BRANCH) | constant | ×0 | ×0 |  | `src/lib/foundation/git_worktree.py:26` |
| [`WORKTREES_HOME`](#interface-WORKTREES_HOME) | constant | ×0 | ×0 |  | `src/lib/foundation/git_worktree.py:25` |
| [`Worktree`](#interface-Worktree) | class | ×0 | ×0 | A checkout of a repository: the clone itself (*is_main*) or a linked one. *branch* is None for a detached HEAD. | `src/lib/foundation/git_worktree.py:58-63` |
| [`WorktreeDirty`](#interface-WorktreeDirty) | class | ×0 | ×0 | The worktree holds uncommitted or untracked changes, removing it needs `force`. | `src/lib/foundation/git_worktree.py:49-50` |
| [`WorktreeError`](#interface-WorktreeError) | class | ×0 | ×0 | A worktree operation refused, with the reason. Other git failures surface as plain GitError. | `src/lib/foundation/git_worktree.py:45-46` |
| [`WorktreeStatus`](#interface-WorktreeStatus) | class | ×0 | ×0 | *ahead* and *behind* count commits against a base branch. | `src/lib/foundation/git_worktree.py:78-83` |
| [`clone_repository`](#interface-clone_repository) | function | ×0 | ×0 | Clone *url*, an https or ssh link or `git@host:owner/repo`, into `~/git/&lt;repository>`. | `src/lib/foundation/git_worktree.py:388-406` |
| [`confirmed_worktree`](#interface-confirmed_worktree) | function | ×0 | ×0 | The innermost linked worktree of *clones* at or above *target* whose `.git` file and clone's record name each other. | `src/lib/foundation/git_worktree.py:151-162` |
| [`create_worktree`](#interface-create_worktree) | function | ×0 | ×0 | Pull *base* and make a worktree on a new branch off it. Folder and branch are named `worktree_name(name)`. | `src/lib/foundation/git_worktree.py:339-359` |
| [`default_base_branch`](#interface-default_base_branch) | function | ×0 | ×0 | The branch new work starts from: `dev` when *known*, else *default*, else the first known one. | `src/lib/foundation/git_worktree.py:202-206` |
| [`default_branch`](#interface-default_branch) | function | ×0 | ×0 | Origin's symbolic default branch, falling back to the main checkout's branch. | `src/lib/foundation/git_worktree.py:192-199` |
| [`default_worktree`](#interface-default_worktree) | function | ×0 | ×0 | The checkout of the default branch, made when there is none. Fetches nothing and leaves other checkouts as they are. | `src/lib/foundation/git_worktree.py:298-324` |
| [`delete_branch`](#interface-delete_branch) | function | ×0 | ×0 | Delete a local branch, never the remote one. Raises BranchNotMerged when commits would be lost. | `src/lib/foundation/git_worktree.py:378-385` |
| [`factory_worktrees_folder`](#interface-factory_worktrees_folder) | function | ×0 | ×0 | Where the factory places a checkout's worktrees; the backend's own go to `WORKTREES_HOME`, also outside `~/git`. | `src/lib/foundation/git_worktree.py:293-295` |
| [`is_clone`](#interface-is_clone) | function | ×0 | ×0 | Whether *directory* is a repository's main checkout, not a linked worktree. | `src/lib/foundation/git_worktree.py:98-100` |
| [`linked_worktree_paths`](#interface-linked_worktree_paths) | function | ×0 | ×0 | The folders `list_worktrees` names besides *clone*, found without starting a process. | `src/lib/foundation/git_worktree.py:121-124` |
| [`overview`](#interface-overview) | function | ×0 | ×0 | The names of the local and `origin` branches, and what `default_branch` and `list_worktrees` answer. | `src/lib/foundation/git_worktree.py:209-223` |
| [`remove_worktree`](#interface-remove_worktree) | function | ×0 | ×0 | Remove a linked worktree, keeping its branch. Raises WorktreeDirty when changes would be lost. | `src/lib/foundation/git_worktree.py:362-375` |
| [`status`](#interface-status) | function | ×0 | ×0 | How *worktree* differs from the local branch *base*; without one it counts no commits. | `src/lib/foundation/git_worktree.py:226-232` |
| [`worktree_name`](#interface-worktree_name) | function | ×0 | ×0 | *name* as folder and branch name, lowercase with single hyphens. The `worktree` agent skill names them the same way. | `src/lib/foundation/git_worktree.py:288-290` |

<a id="interface-LANDED_HISTORY_MERGE"></a>

**`LANDED_HISTORY_MERGE`** · `src/lib/foundation/git_worktree.py:34` · constant · ×2 files · ×2 uses

```python
LANDED_HISTORY_MERGE
```

<a id="interface-branches_with_unmerged_work"></a>

**`branches_with_unmerged_work`** · `src/lib/foundation/git_worktree.py:235-252` · function · ×1 files · ×2 uses

```python
def branches_with_unmerged_work(repository: Path, branches: Iterable[tuple[str, str]]) -> set[str]
```

Those of *branches* (each with its target branch) that hold work their target lacks, uncommitted files included.

Work that landed as one squashed commit or under a landed ref of the factory counts as merged, a branch whose target
is gone as unmerged. A branch that is gone itself is left out.

<a id="interface-list_worktrees"></a>

**`list_worktrees`** · `src/lib/foundation/git_worktree.py:103-118` · function · ×1 files · ×1 uses

```python
def list_worktrees(repository: Path) -> list[Worktree]
```

The clone first, then its worktrees by path. Missing and prunable worktrees are skipped.

<a id="interface-BranchNotMerged"></a>

**`BranchNotMerged`** · `src/lib/foundation/git_worktree.py:53-54` · class · ×0 files · ×0 uses

```python
class BranchNotMerged(WorktreeError)
```

The branch has commits no other branch holds, deleting it needs `force`.

<a id="interface-CLONES_HOME"></a>

**`CLONES_HOME`** · `src/lib/foundation/git_worktree.py:24` · constant · ×0 files · ×0 uses

```python
CLONES_HOME
```

<a id="interface-CloneOverview"></a>

**`CloneOverview`** · `src/lib/foundation/git_worktree.py:67-74` · class · ×0 files · ×0 uses

```python
class CloneOverview
```

A clone's branches and worktrees. *compared_base* is *default_base* when that is a local branch.

<a id="interface-PREFERRED_BASE_BRANCH"></a>

**`PREFERRED_BASE_BRANCH`** · `src/lib/foundation/git_worktree.py:26` · constant · ×0 files · ×0 uses

```python
PREFERRED_BASE_BRANCH
```

<a id="interface-WORKTREES_HOME"></a>

**`WORKTREES_HOME`** · `src/lib/foundation/git_worktree.py:25` · constant · ×0 files · ×0 uses

```python
WORKTREES_HOME
```

<a id="interface-Worktree"></a>

**`Worktree`** · `src/lib/foundation/git_worktree.py:58-63` · class · ×0 files · ×0 uses

```python
class Worktree
```

A checkout of a repository: the clone itself (*is_main*) or a linked one. *branch* is None for a detached HEAD.

<a id="interface-WorktreeDirty"></a>

**`WorktreeDirty`** · `src/lib/foundation/git_worktree.py:49-50` · class · ×0 files · ×0 uses

```python
class WorktreeDirty(WorktreeError)
```

The worktree holds uncommitted or untracked changes, removing it needs `force`.

<a id="interface-WorktreeError"></a>

**`WorktreeError`** · `src/lib/foundation/git_worktree.py:45-46` · class · ×0 files · ×0 uses

```python
class WorktreeError(GitError)
```

A worktree operation refused, with the reason. Other git failures surface as plain GitError.

<a id="interface-WorktreeStatus"></a>

**`WorktreeStatus`** · `src/lib/foundation/git_worktree.py:78-83` · class · ×0 files · ×0 uses

```python
class WorktreeStatus
```

*ahead* and *behind* count commits against a base branch.

<a id="interface-clone_repository"></a>

**`clone_repository`** · `src/lib/foundation/git_worktree.py:388-406` · function · ×0 files · ×0 uses

```python
def clone_repository(url: str) -> Path
```

Clone *url*, an https or ssh link or `git@host:owner/repo`, into `~/git/<repository>`.

An existing folder is refused, never reused. A failed clone leaves none behind.

<a id="interface-confirmed_worktree"></a>

**`confirmed_worktree`** · `src/lib/foundation/git_worktree.py:151-162` · function · ×0 files · ×0 uses

```python
def confirmed_worktree(target: Path, clones: Iterable[Path]) -> Path | None
```

The innermost linked worktree of *clones* at or above *target* whose `.git` file and clone's record name each other.

Reads only the records such files point to. None does not rule a worktree out: `linked_worktree_paths` also lists
one whose `.git` file is gone or points elsewhere.

<a id="interface-create_worktree"></a>

**`create_worktree`** · `src/lib/foundation/git_worktree.py:339-359` · function · ×0 files · ×0 uses

```python
def create_worktree(repository: Path, name: str, base: str) -> Worktree
```

Pull *base* and make a worktree on a new branch off it. Folder and branch are named `worktree_name(name)`.

An existing branch or folder is refused, never reused.

<a id="interface-default_base_branch"></a>

**`default_base_branch`** · `src/lib/foundation/git_worktree.py:202-206` · function · ×0 files · ×0 uses

```python
def default_base_branch(known: list[str], default: str | None) -> str | None
```

The branch new work starts from: `dev` when *known*, else *default*, else the first known one.

<a id="interface-default_branch"></a>

**`default_branch`** · `src/lib/foundation/git_worktree.py:192-199` · function · ×0 files · ×0 uses

```python
def default_branch(repository: Path) -> str | None
```

Origin's symbolic default branch, falling back to the main checkout's branch.

<a id="interface-default_worktree"></a>

**`default_worktree`** · `src/lib/foundation/git_worktree.py:298-324` · function · ×0 files · ×0 uses

```python
def default_worktree(repository: Path) -> Worktree
```

The checkout of the default branch, made when there is none. Fetches nothing and leaves other checkouts as they are.

<a id="interface-delete_branch"></a>

**`delete_branch`** · `src/lib/foundation/git_worktree.py:378-385` · function · ×0 files · ×0 uses

```python
def delete_branch(repository: Path, branch: str, *, force: bool = False) -> None
```

Delete a local branch, never the remote one. Raises BranchNotMerged when commits would be lost.

<a id="interface-factory_worktrees_folder"></a>

**`factory_worktrees_folder`** · `src/lib/foundation/git_worktree.py:293-295` · function · ×0 files · ×0 uses

```python
def factory_worktrees_folder(checkout: Path) -> Path
```

Where the factory places a checkout's worktrees; the backend's own go to `WORKTREES_HOME`, also outside `~/git`.

<a id="interface-is_clone"></a>

**`is_clone`** · `src/lib/foundation/git_worktree.py:98-100` · function · ×0 files · ×0 uses

```python
def is_clone(directory: Path) -> bool
```

Whether *directory* is a repository's main checkout, not a linked worktree.

<a id="interface-linked_worktree_paths"></a>

**`linked_worktree_paths`** · `src/lib/foundation/git_worktree.py:121-124` · function · ×0 files · ×0 uses

```python
def linked_worktree_paths(clone: Path) -> list[Path]
```

The folders `list_worktrees` names besides *clone*, found without starting a process.

<a id="interface-overview"></a>

**`overview`** · `src/lib/foundation/git_worktree.py:209-223` · function · ×0 files · ×0 uses

```python
def overview(clone: Path) -> CloneOverview
```

The names of the local and `origin` branches, and what `default_branch` and `list_worktrees` answer.

Asks git less often than those questions one by one.

<a id="interface-remove_worktree"></a>

**`remove_worktree`** · `src/lib/foundation/git_worktree.py:362-375` · function · ×0 files · ×0 uses

```python
def remove_worktree(repository: Path, path: str, *, force: bool = False) -> None
```

Remove a linked worktree, keeping its branch. Raises WorktreeDirty when changes would be lost.

<a id="interface-status"></a>

**`status`** · `src/lib/foundation/git_worktree.py:226-232` · function · ×0 files · ×0 uses

```python
def status(worktree: Path, base: str | None) -> WorktreeStatus
```

How *worktree* differs from the local branch *base*; without one it counts no commits.

<a id="interface-worktree_name"></a>

**`worktree_name`** · `src/lib/foundation/git_worktree.py:288-290` · function · ×0 files · ×0 uses

```python
def worktree_name(name: str) -> str
```

*name* as folder and branch name, lowercase with single hyphens. The `worktree` agent skill names them the same way.
