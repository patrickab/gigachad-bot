# `src/lib/factory_client/factory_task_code.py`

Finds a factory task's current code and computes its diff or exports it, without touching the task's worktree.

The factory reuses its worktree folders (extra checkouts agents work in), so a folder that once held a task may by now hold another task's code. This module works out from git where the task's code really is: the merged commit, the worktree that has its branch checked out, or the branch.

Consumes:
- The task's repository, branch, target branch and merged commit from its caller
- The base of an unmerged task's diff from its caller, who asks the factory for it
- git in the repository's checkout, whose worktree list says which folder holds the task's branch

Provides:
- The task's diff against its base, with line counts per file and lockfiles last
- A diff over the size limit leaves out whole files and names them with their status
- The task's files as plain files in a new folder
- An error when the code is gone or the task has no target branch yet, also as a check before the factory is asked

Invariants:
- No unmerged task's folder is read but the one git lists on the task's branch at that moment

Facts:
- Without a base from the caller the diff starts at the merge base with the target, which shows a stacked task's predecessors as its own changes
- A merged task is compared with the merge commit's first parent, not with its target branch or a given base
- The diff text holds at most one million characters in whole file sections; a section that does not fit is skipped and later ones may still be shown; the file counts stay complete
- A file git quotes in its diff --git line is listed as omitted once the diff is over the limit
- A worktree can stand on a branch whose ref is missing; its diff is refused as unavailable instead of failing with a git error
- The diff runs git commands side by side on its own short-lived threads, each in a copy of the caller's context so their performance records stay in the request's trace
- For an unmerged task's base and head, a failing base wins over the head's error; what is missing is asked of git only after a command failed
- The export destination must not exist yet, and the archive is held in memory
- Calls block on git, so async callers run them in a thread

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/git_worktree.py`](../foundation/git_worktree.py.md)

## Imported by

- [`src/backend/routes/factory.py`](../../backend/routes/factory.py.md)
- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/lib/previews/factory_preview.py`](../previews/factory_preview.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryTaskRef`](#interface-FactoryTaskRef) | class | ×3 | ×9 | What locates a task's code. | `src/lib/factory_client/factory_task_code.py:29-36` |
| [`TaskCodeUnavailable`](#interface-TaskCodeUnavailable) | class | ×3 | ×4 | The task's code or its base cannot be found any more (or yet). | `src/lib/factory_client/factory_task_code.py:39-40` |
| [`DiffStart`](#interface-DiffStart) | unknown | ×2 | ×3 |  | `src/lib/factory_client/factory_task_code.py` |
| [`TaskDiff`](#interface-TaskDiff) | class | ×2 | ×2 | *files* are all changed files, *omitted* those that `diff` leaves out to stay within its size limit. | `src/lib/factory_client/factory_task_code.py:63-71` |
| [`task_diff`](#interface-task_diff) | function | ×2 | ×2 | The task's code against its base, lockfiles last; a diff over `MAX_PATCH_CHARS` leaves out whole files. | `src/lib/factory_client/factory_task_code.py:213-232` |
| [`export_task_code`](#interface-export_task_code) | function | ×1 | ×1 | Write the files of the task's head into *destination*, which must not exist yet. | `src/lib/factory_client/factory_task_code.py:235-245` |
| [`require_diffable`](#interface-require_diffable) | function | ×1 | ×1 | Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit. | `src/lib/factory_client/factory_task_code.py:120-132` |
| [`task_folder`](#interface-task_folder) | function | ×1 | ×1 | The folder that holds the task's code now: its worktree, or the repository's checkout once it merged. | `src/lib/factory_client/factory_task_code.py:91-98` |
| [`FileCounts`](#interface-FileCounts) | class | ×0 | ×0 |  | `src/lib/factory_client/factory_task_code.py:43-48` |
| [`LOCKFILE_NAMES`](#interface-LOCKFILE_NAMES) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_task_code.py:23` |
| [`MAX_PATCH_CHARS`](#interface-MAX_PATCH_CHARS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_task_code.py:22` |
| [`OmittedFile`](#interface-OmittedFile) | class | ×0 | ×0 |  | `src/lib/factory_client/factory_task_code.py:56-60` |
| [`SHORT_ID_LENGTH`](#interface-SHORT_ID_LENGTH) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_task_code.py:24` |
| [`task_head`](#interface-task_head) | function | ×0 | ×0 | Commit or tree id of the task's code now, uncommitted work included. | `src/lib/factory_client/factory_task_code.py:101-111` |

<a id="interface-FactoryTaskRef"></a>

**`FactoryTaskRef`** · `src/lib/factory_client/factory_task_code.py:29-36` · class · ×3 files · ×9 uses

```python
class FactoryTaskRef
```

What locates a task's code.

<a id="interface-TaskCodeUnavailable"></a>

**`TaskCodeUnavailable`** · `src/lib/factory_client/factory_task_code.py:39-40` · class · ×3 files · ×4 uses

```python
class TaskCodeUnavailable(LookupError)
```

The task's code or its base cannot be found any more (or yet).

<a id="interface-DiffStart"></a>

**`DiffStart`** · `src/lib/factory_client/factory_task_code.py` · unknown · ×2 files · ×3 uses

<a id="interface-TaskDiff"></a>

**`TaskDiff`** · `src/lib/factory_client/factory_task_code.py:63-71` · class · ×2 files · ×2 uses

```python
class TaskDiff(BaseModel)
```

*files* are all changed files, *omitted* those that `diff` leaves out to stay within its size limit.

<a id="interface-task_diff"></a>

**`task_diff`** · `src/lib/factory_client/factory_task_code.py:213-232` · function · ×2 files · ×2 uses

```python
def task_diff(task: FactoryTaskRef, factory_base: str | None = None) -> TaskDiff
```

The task's code against its base, lockfiles last; a diff over `MAX_PATCH_CHARS` leaves out whole files.

factory_base : str | None
    str -> the commit the factory diffs an unmerged task against; a merged task ignores it
    None -> where the task's branch left its target

<a id="interface-export_task_code"></a>

**`export_task_code`** · `src/lib/factory_client/factory_task_code.py:235-245` · function · ×1 files · ×1 uses

```python
def export_task_code(task: FactoryTaskRef, destination: Path) -> None
```

Write the files of the task's head into *destination*, which must not exist yet.

<a id="interface-require_diffable"></a>

**`require_diffable`** · `src/lib/factory_client/factory_task_code.py:120-132` · function · ×1 files · ×1 uses

```python
def require_diffable(task: FactoryTaskRef) -> None
```

Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit.

<a id="interface-task_folder"></a>

**`task_folder`** · `src/lib/factory_client/factory_task_code.py:91-98` · function · ×1 files · ×1 uses

```python
def task_folder(task: FactoryTaskRef) -> Path
```

The folder that holds the task's code now: its worktree, or the repository's checkout once it merged.

<a id="interface-FileCounts"></a>

**`FileCounts`** · `src/lib/factory_client/factory_task_code.py:43-48` · class · ×0 files · ×0 uses

```python
class FileCounts(BaseModel)
```

<a id="interface-LOCKFILE_NAMES"></a>

**`LOCKFILE_NAMES`** · `src/lib/factory_client/factory_task_code.py:23` · constant · ×0 files · ×0 uses

```python
LOCKFILE_NAMES
```

<a id="interface-MAX_PATCH_CHARS"></a>

**`MAX_PATCH_CHARS`** · `src/lib/factory_client/factory_task_code.py:22` · constant · ×0 files · ×0 uses

```python
MAX_PATCH_CHARS
```

<a id="interface-OmittedFile"></a>

**`OmittedFile`** · `src/lib/factory_client/factory_task_code.py:56-60` · class · ×0 files · ×0 uses

```python
class OmittedFile(BaseModel)
```

<a id="interface-SHORT_ID_LENGTH"></a>

**`SHORT_ID_LENGTH`** · `src/lib/factory_client/factory_task_code.py:24` · constant · ×0 files · ×0 uses

```python
SHORT_ID_LENGTH
```

<a id="interface-task_head"></a>

**`task_head`** · `src/lib/factory_client/factory_task_code.py:101-111` · function · ×0 files · ×0 uses

```python
def task_head(task: FactoryTaskRef) -> str
```

Commit or tree id of the task's code now, uncommitted work included.
