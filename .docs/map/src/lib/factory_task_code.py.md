# `src/lib/factory_task_code.py`

Finds a factory task's current code and computes its diff or exports it, without touching the task's worktree.

The factory reuses its worktree folders (extra checkouts agents work in), so a folder that once held a task may by now hold another task's code. This module works out from git where the task's code really is: the merged commit, the worktree that has its branch checked out, or the branch. Task previews use the export to run that code.

Consumes:
- The task's repository, branch, target branch and merged commit from its caller
- git in the repository's checkout, whose worktree list says which folder holds the task's branch

Provides:
- The task's diff against the point where it branched off, with line counts per file and lockfiles last
- The path and status of each changed file the diff leaves out for its size
- The task's files as plain files in a new folder
- An error when the code is gone or the task has no target branch yet

Invariants:
- No folder is read but the one git lists on the task's branch at that moment
- The worktree's own index is never written: a snapshot of uncommitted work is staged in a scratch copy
- The diff text holds whole files only and stays within one million characters

Facts:
- Over the limit, a file that does not fit is skipped and later, smaller ones are still taken; the file counts stay complete
- Over the limit, a file whose name git quotes (such as one with a double quote) is named as left out even when its section is in the diff
- Bytes that are not UTF-8 show as replacement characters in the diff, while a path that is not UTF-8 still fails it
- Snapshots include untracked files but leave out nested git repositories
- A merged task is compared with the merge commit's first parent, not with its target branch
- A worktree can stand on a branch whose ref is missing; its diff is refused as unavailable instead of failing with a git error
- The export destination must not exist yet, and the archive is held in memory
- Calls block on git, so async callers run them in a thread

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/git.py`](git.py.md)
- [`src/lib/git_worktree.py`](git_worktree.py.md)

## Imported by

- [`src/backend/routes/factory.py`](../backend/routes/factory.py.md)
- [`src/backend/routes/thread_workspace.py`](../backend/routes/thread_workspace.py.md)
- [`src/lib/factory_preview.py`](factory_preview.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryTaskRef`](#interface-FactoryTaskRef) | class | ×3 | ×8 | What locates a task's code. `target` is the branch it merges into, None until the task started. | `src/lib/factory_task_code.py:31-38` |
| [`TaskCodeUnavailable`](#interface-TaskCodeUnavailable) | class | ×3 | ×3 | The task's code or its base cannot be found any more (or yet). | `src/lib/factory_task_code.py:41-42` |
| [`TaskDiff`](#interface-TaskDiff) | class | ×2 | ×2 |  | `src/lib/factory_task_code.py:53-58` |
| [`task_diff`](#interface-task_diff) | function | ×2 | ×2 | The task's code against where it branched off its target, lockfiles last. | `src/lib/factory_task_code.py:145-153` |
| [`export_task_code`](#interface-export_task_code) | function | ×1 | ×1 | Write the files of the task's head into *destination*, which must not exist yet. | `src/lib/factory_task_code.py:156-166` |
| [`FileCounts`](#interface-FileCounts) | class | ×0 | ×0 |  | `src/lib/factory_task_code.py:45-50` |
| [`LOCKFILE_NAMES`](#interface-LOCKFILE_NAMES) | constant | ×0 | ×0 |  | `src/lib/factory_task_code.py:26` |
| [`MAX_PATCH_CHARS`](#interface-MAX_PATCH_CHARS) | constant | ×0 | ×0 |  | `src/lib/factory_task_code.py:25` |
| [`SHORT_ID_LENGTH`](#interface-SHORT_ID_LENGTH) | constant | ×0 | ×0 |  | `src/lib/factory_task_code.py:27` |
| [`task_head`](#interface-task_head) | function | ×0 | ×0 | Commit or tree id of the task's code now. | `src/lib/factory_task_code.py:90-100` |

<a id="interface-FactoryTaskRef"></a>

**`FactoryTaskRef`** · `src/lib/factory_task_code.py:31-38` · class · ×3 files · ×8 uses

```python
class FactoryTaskRef
```

What locates a task's code. `target` is the branch it merges into, None until the task started.

<a id="interface-TaskCodeUnavailable"></a>

**`TaskCodeUnavailable`** · `src/lib/factory_task_code.py:41-42` · class · ×3 files · ×3 uses

```python
class TaskCodeUnavailable(LookupError)
```

The task's code or its base cannot be found any more (or yet).

<a id="interface-TaskDiff"></a>

**`TaskDiff`** · `src/lib/factory_task_code.py:53-58` · class · ×2 files · ×2 uses

```python
class TaskDiff(BaseModel)
```

<a id="interface-task_diff"></a>

**`task_diff`** · `src/lib/factory_task_code.py:145-153` · function · ×2 files · ×2 uses

```python
def task_diff(task: FactoryTaskRef) -> TaskDiff
```

The task's code against where it branched off its target, lockfiles last.

<a id="interface-export_task_code"></a>

**`export_task_code`** · `src/lib/factory_task_code.py:156-166` · function · ×1 files · ×1 uses

```python
def export_task_code(task: FactoryTaskRef, destination: Path) -> None
```

Write the files of the task's head into *destination*, which must not exist yet.

<a id="interface-FileCounts"></a>

**`FileCounts`** · `src/lib/factory_task_code.py:45-50` · class · ×0 files · ×0 uses

```python
class FileCounts(BaseModel)
```

<a id="interface-LOCKFILE_NAMES"></a>

**`LOCKFILE_NAMES`** · `src/lib/factory_task_code.py:26` · constant · ×0 files · ×0 uses

```python
LOCKFILE_NAMES
```

<a id="interface-MAX_PATCH_CHARS"></a>

**`MAX_PATCH_CHARS`** · `src/lib/factory_task_code.py:25` · constant · ×0 files · ×0 uses

```python
MAX_PATCH_CHARS
```

<a id="interface-SHORT_ID_LENGTH"></a>

**`SHORT_ID_LENGTH`** · `src/lib/factory_task_code.py:27` · constant · ×0 files · ×0 uses

```python
SHORT_ID_LENGTH
```

<a id="interface-task_head"></a>

**`task_head`** · `src/lib/factory_task_code.py:90-100` · function · ×0 files · ×0 uses

```python
def task_head(task: FactoryTaskRef) -> str
```

Commit or tree id of the task's code now.
