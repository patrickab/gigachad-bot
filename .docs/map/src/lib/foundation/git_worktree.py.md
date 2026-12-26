# `src/lib/foundation/git_worktree.py`

Clones and their worktrees: clone, list, create, remove, and delete branches.

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imports

- [`src/lib/foundation/git.py`](git.py.md)

## Imported by

- [`src/backend/routes/file_git.py`](../../backend/routes/file_git.py.md)
- [`src/backend/routes/file_roots.py`](../../backend/routes/file_roots.py.md)
- [`src/lib/factory_client/factory_task_code.py`](../factory_client/factory_task_code.py.md)
- [`src/lib/host_files/file_roots.py`](../host_files/file_roots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`list_worktrees`](#interface-list_worktrees) | function | ×1 | ×1 | The clone first, then its worktrees by path. Missing and prunable worktrees are skipped. | `src/lib/foundation/git_worktree.py:83-98` |
| [`BranchNotMerged`](#interface-BranchNotMerged) | class | ×0 | ×0 | The branch has commits no other branch holds, deleting it needs `force`. | `src/lib/foundation/git_worktree.py:44-45` |
| [`CLONES_HOME`](#interface-CLONES_HOME) | constant | ×0 | ×0 |  | `src/lib/foundation/git_worktree.py:21` |
| [`PREFERRED_BASE_BRANCH`](#interface-PREFERRED_BASE_BRANCH) | constant | ×0 | ×0 |  | `src/lib/foundation/git_worktree.py:23` |
| [`WORKTREES_HOME`](#interface-WORKTREES_HOME) | constant | ×0 | ×0 |  | `src/lib/foundation/git_worktree.py:22` |
| [`Worktree`](#interface-Worktree) | class | ×0 | ×0 | *branch* is None for a detached HEAD, *is_main* marks the clone itself. | `src/lib/foundation/git_worktree.py:49-54` |
| [`WorktreeDirty`](#interface-WorktreeDirty) | class | ×0 | ×0 | The worktree holds uncommitted or untracked changes, removing it needs `force`. | `src/lib/foundation/git_worktree.py:40-41` |
| [`WorktreeError`](#interface-WorktreeError) | class | ×0 | ×0 | A worktree operation refused, with the reason. Other git failures surface as plain GitError. | `src/lib/foundation/git_worktree.py:36-37` |
| [`WorktreeStatus`](#interface-WorktreeStatus) | class | ×0 | ×0 | *ahead*/*behind* count commits against the repository's base branch. | `src/lib/foundation/git_worktree.py:58-63` |
| [`branches`](#interface-branches) | function | ×0 | ×0 | Local branches plus those only on `origin`, by name. | `src/lib/foundation/git_worktree.py:128-133` |
| [`clone_repository`](#interface-clone_repository) | function | ×0 | ×0 | Clone an https or ssh repository *url* into `~/git/&lt;repository>`. | `src/lib/foundation/git_worktree.py:265-285` |
| [`create_worktree`](#interface-create_worktree) | function | ×0 | ×0 | Pull *base*, then branch `&lt;name>` off it into `~/git/worktrees/&lt;repository>/&lt;name>`. | `src/lib/foundation/git_worktree.py:215-236` |
| [`default_base_branch`](#interface-default_base_branch) | function | ×0 | ×0 | `dev` when among the *known* `branches`, else *default* (`default_branch`), else the first known branch. | `src/lib/foundation/git_worktree.py:148-152` |
| [`default_branch`](#interface-default_branch) | function | ×0 | ×0 | Origin's symbolic default branch, falling back to the main checkout's branch. | `src/lib/foundation/git_worktree.py:136-145` |
| [`default_worktree`](#interface-default_worktree) | function | ×0 | ×0 | Reuse or check out the default branch without fetching or changing another checkout. | `src/lib/foundation/git_worktree.py:174-200` |
| [`delete_branch`](#interface-delete_branch) | function | ×0 | ×0 | Delete a local branch, never the remote one. Raises BranchNotMerged when commits would be lost. | `src/lib/foundation/git_worktree.py:255-262` |
| [`is_clone`](#interface-is_clone) | function | ×0 | ×0 | A repository's main checkout: it holds the `.git` folder its worktrees share. | `src/lib/foundation/git_worktree.py:78-80` |
| [`linked_worktree_paths`](#interface-linked_worktree_paths) | function | ×0 | ×0 | The folders of the worktrees `list_worktrees` names besides *clone*, read from its git folder without starting git. | `src/lib/foundation/git_worktree.py:101-117` |
| [`local_branch`](#interface-local_branch) | function | ×0 | ×0 | *name* when it is a local branch of *repository*, else None. Its worktrees share the refs, so one probe serves all. | `src/lib/foundation/git_worktree.py:155-157` |
| [`remove_worktree`](#interface-remove_worktree) | function | ×0 | ×0 | Remove a linked worktree, keeping its branch. Raises WorktreeDirty when changes would be lost. | `src/lib/foundation/git_worktree.py:239-252` |
| [`status`](#interface-status) | function | ×0 | ×0 | Uncommitted files of *worktree* and its commits ahead of / behind the local branch *base* (`local_branch`), none… | `src/lib/foundation/git_worktree.py:160-166` |
| [`worktree_name`](#interface-worktree_name) | function | ×0 | ×0 | The skill's slug: lowercase, non-alphanumerics to single hyphens, trimmed. | `src/lib/foundation/git_worktree.py:169-171` |

<a id="interface-list_worktrees"></a>

**`list_worktrees`** · `src/lib/foundation/git_worktree.py:83-98` · function · ×1 files · ×1 uses

```python
def list_worktrees(repository: Path) -> list[Worktree]
```

The clone first, then its worktrees by path. Missing and prunable worktrees are skipped.

<a id="interface-BranchNotMerged"></a>

**`BranchNotMerged`** · `src/lib/foundation/git_worktree.py:44-45` · class · ×0 files · ×0 uses

```python
class BranchNotMerged(WorktreeError)
```

The branch has commits no other branch holds, deleting it needs `force`.

<a id="interface-CLONES_HOME"></a>

**`CLONES_HOME`** · `src/lib/foundation/git_worktree.py:21` · constant · ×0 files · ×0 uses

```python
CLONES_HOME
```

<a id="interface-PREFERRED_BASE_BRANCH"></a>

**`PREFERRED_BASE_BRANCH`** · `src/lib/foundation/git_worktree.py:23` · constant · ×0 files · ×0 uses

```python
PREFERRED_BASE_BRANCH
```

<a id="interface-WORKTREES_HOME"></a>

**`WORKTREES_HOME`** · `src/lib/foundation/git_worktree.py:22` · constant · ×0 files · ×0 uses

```python
WORKTREES_HOME
```

<a id="interface-Worktree"></a>

**`Worktree`** · `src/lib/foundation/git_worktree.py:49-54` · class · ×0 files · ×0 uses

```python
class Worktree
```

*branch* is None for a detached HEAD, *is_main* marks the clone itself.

<a id="interface-WorktreeDirty"></a>

**`WorktreeDirty`** · `src/lib/foundation/git_worktree.py:40-41` · class · ×0 files · ×0 uses

```python
class WorktreeDirty(WorktreeError)
```

The worktree holds uncommitted or untracked changes, removing it needs `force`.

<a id="interface-WorktreeError"></a>

**`WorktreeError`** · `src/lib/foundation/git_worktree.py:36-37` · class · ×0 files · ×0 uses

```python
class WorktreeError(GitError)
```

A worktree operation refused, with the reason. Other git failures surface as plain GitError.

<a id="interface-WorktreeStatus"></a>

**`WorktreeStatus`** · `src/lib/foundation/git_worktree.py:58-63` · class · ×0 files · ×0 uses

```python
class WorktreeStatus
```

*ahead*/*behind* count commits against the repository's base branch.

<a id="interface-branches"></a>

**`branches`** · `src/lib/foundation/git_worktree.py:128-133` · function · ×0 files · ×0 uses

```python
def branches(repository: Path) -> list[str]
```

Local branches plus those only on `origin`, by name.

<a id="interface-clone_repository"></a>

**`clone_repository`** · `src/lib/foundation/git_worktree.py:265-285` · function · ×0 files · ×0 uses

```python
def clone_repository(url: str) -> Path
```

Clone an https or ssh repository *url* into `~/git/<repository>`.

- Accepts `https://host/owner/repo(.git)`, `ssh://git@host/owner/repo(.git)` and `git@host:owner/repo(.git)`
- An existing folder is refused, never reused
- A failed or timed out clone leaves no folder behind

<a id="interface-create_worktree"></a>

**`create_worktree`** · `src/lib/foundation/git_worktree.py:215-236` · function · ×0 files · ×0 uses

```python
def create_worktree(repository: Path, name: str, base: str) -> Worktree
```

Pull *base*, then branch `<name>` off it into `~/git/worktrees/<repository>/<name>`.

- *name* is slugged like the skill does, branch and folder share it
- An existing branch or folder is refused, never reused

<a id="interface-default_base_branch"></a>

**`default_base_branch`** · `src/lib/foundation/git_worktree.py:148-152` · function · ×0 files · ×0 uses

```python
def default_base_branch(known: list[str], default: str | None) -> str | None
```

`dev` when among the *known* `branches`, else *default* (`default_branch`), else the first known branch.

<a id="interface-default_branch"></a>

**`default_branch`** · `src/lib/foundation/git_worktree.py:136-145` · function · ×0 files · ×0 uses

```python
def default_branch(repository: Path) -> str | None
```

Origin's symbolic default branch, falling back to the main checkout's branch.

<a id="interface-default_worktree"></a>

**`default_worktree`** · `src/lib/foundation/git_worktree.py:174-200` · function · ×0 files · ×0 uses

```python
def default_worktree(repository: Path) -> Worktree
```

Reuse or check out the default branch without fetching or changing another checkout.

<a id="interface-delete_branch"></a>

**`delete_branch`** · `src/lib/foundation/git_worktree.py:255-262` · function · ×0 files · ×0 uses

```python
def delete_branch(repository: Path, branch: str, *, force: bool = False) -> None
```

Delete a local branch, never the remote one. Raises BranchNotMerged when commits would be lost.

<a id="interface-is_clone"></a>

**`is_clone`** · `src/lib/foundation/git_worktree.py:78-80` · function · ×0 files · ×0 uses

```python
def is_clone(directory: Path) -> bool
```

A repository's main checkout: it holds the `.git` folder its worktrees share.

<a id="interface-linked_worktree_paths"></a>

**`linked_worktree_paths`** · `src/lib/foundation/git_worktree.py:101-117` · function · ×0 files · ×0 uses

```python
def linked_worktree_paths(clone: Path) -> list[Path]
```

The folders of the worktrees `list_worktrees` names besides *clone*, read from its git folder without starting git.

- Each `.git/worktrees/<id>/gitdir` names the worktree's `.git` file, absolute or relative to its own folder
- A removed worktree is left out, as is one without its `.git` file unless it is locked

<a id="interface-local_branch"></a>

**`local_branch`** · `src/lib/foundation/git_worktree.py:155-157` · function · ×0 files · ×0 uses

```python
def local_branch(repository: Path, name: str | None) -> str | None
```

*name* when it is a local branch of *repository*, else None. Its worktrees share the refs, so one probe serves all.

<a id="interface-remove_worktree"></a>

**`remove_worktree`** · `src/lib/foundation/git_worktree.py:239-252` · function · ×0 files · ×0 uses

```python
def remove_worktree(repository: Path, path: str, *, force: bool = False) -> None
```

Remove a linked worktree, keeping its branch. Raises WorktreeDirty when changes would be lost.

<a id="interface-status"></a>

**`status`** · `src/lib/foundation/git_worktree.py:160-166` · function · ×0 files · ×0 uses

```python
def status(worktree: Path, base: str | None) -> WorktreeStatus
```

Uncommitted files of *worktree* and its commits ahead of / behind the local branch *base* (`local_branch`), none without one.

<a id="interface-worktree_name"></a>

**`worktree_name`** · `src/lib/foundation/git_worktree.py:169-171` · function · ×0 files · ×0 uses

```python
def worktree_name(name: str) -> str
```

The skill's slug: lowercase, non-alphanumerics to single hyphens, trimmed.
