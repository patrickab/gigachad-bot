# `src/backend/routes/file_git.py`

Git API for mounted folders: changed files and their diffs, and creating or removing worktrees of a clone.

Consumes:
- Git, run synchronously on the host in the mounted folder.
- File roots: which folders are mounted.

Provides:
- Changed files against HEAD, single patches, and both full texts for a side-by-side diff.
- All worktrees of a clone; uncommitted file count and commits ahead and behind the base only for the clone, the default branch's checkout, file mounts and the `checkout` the request names, null for the others.
- 409 when removing would lose uncommitted changes or delete an unmerged branch, unless forced; other git refusals 400.

Invariants:
- Diffs work anywhere inside a file root or its worktrees, and for logins with host access in any linked git worktree on the host; worktree routes accept only a registered mount itself.
- Which worktrees get counts must cover every row the sidebar lists (`useWorktrees.tsx`).

Facts:
- No route here asks for host access: a login that has a mount but no host access can still create and remove worktrees and branches of it.
- Each counted worktree costs up to two git commands, run one after the other; the others cost none.
- A diff of a worktree outside the mounts first lists the worktrees of every mounted clone to admit the path.
- `counts=false` skips line counts and file stamps for a cheaper listing.
- A folder that is no git repository or clone is a normal answer with a flag, not an error.
- Removing a worktree keeps its branch; deleting the branch is a separate call.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/foundation/git.py`](../../lib/foundation/git.py.md)
- [`src/lib/foundation/git_worktree.py`](../../lib/foundation/git_worktree.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_files/git_diff.py`](../../lib/host_files/git_diff.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CreateWorktreeBody`](#interface-CreateWorktreeBody) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:72-75` |
| [`DefaultWorktreeBody`](#interface-DefaultWorktreeBody) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:68-69` |
| [`DiffContentResponse`](#interface-DiffContentResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:44-46` |
| [`DiffFile`](#interface-DiffFile) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:25-30` |
| [`DiffStatusResponse`](#interface-DiffStatusResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:33-35` |
| [`FileDiffResponse`](#interface-FileDiffResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:38-41` |
| [`WorktreeEntry`](#interface-WorktreeEntry) | class | ×0 | ×0 | The counts are null for a worktree the sidebar does not show, whose status is not read. | `src/backend/routes/file_git.py:49-57` |
| [`WorktreeListResponse`](#interface-WorktreeListResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:60-65` |
| [`create_worktree`](#interface-create_worktree) | function | ×0 | ×0 | Pull *base* and branch a new worktree off it, `name` is the branch. | `src/backend/routes/file_git.py:169-173` |
| [`default_worktree`](#interface-default_worktree) | function | ×0 | ×0 | Open the inferred default branch, creating its checkout only when needed. | `src/backend/routes/file_git.py:177-181` |
| [`delete_worktree_branch`](#interface-delete_worktree_branch) | function | ×0 | ×0 | Delete a local branch. 409 when it is not fully merged and *force* is off. | `src/backend/routes/file_git.py:195-201` |
| [`list_changed_files`](#interface-list_changed_files) | function | ×0 | ×0 | Files of the git working tree at *root* that differ from HEAD; `counts=false` skips line counts and stamps. | `src/backend/routes/file_git.py:102-117` |
| [`list_worktrees`](#interface-list_worktrees) | function | ×0 | ×0 | Worktrees of the clone mounted at *root*. | `src/backend/routes/file_git.py:140-165` |
| [`read_diff_content`](#interface-read_diff_content) | function | ×0 | ×0 | HEAD and working-tree text of *path* (relative to *root*) for the native Neovim diff. | `src/backend/routes/file_git.py:130-136` |
| [`read_file_diff`](#interface-read_file_diff) | function | ×0 | ×0 | Unified patch of *path* (relative to *root*) against HEAD, `supported=false` for binary or oversized files. | `src/backend/routes/file_git.py:121-126` |
| [`remove_worktree`](#interface-remove_worktree) | function | ×0 | ×0 | Remove a worktree, keeping its branch. 409 when it holds uncommitted changes and *force* is off. | `src/backend/routes/file_git.py:185-191` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/file_git.py:19` |

<a id="interface-CreateWorktreeBody"></a>

**`CreateWorktreeBody`** · `src/backend/routes/file_git.py:72-75` · class · ×0 files · ×0 uses

```python
class CreateWorktreeBody(BaseModel)
```

<a id="interface-DefaultWorktreeBody"></a>

**`DefaultWorktreeBody`** · `src/backend/routes/file_git.py:68-69` · class · ×0 files · ×0 uses

```python
class DefaultWorktreeBody(BaseModel)
```

<a id="interface-DiffContentResponse"></a>

**`DiffContentResponse`** · `src/backend/routes/file_git.py:44-46` · class · ×0 files · ×0 uses

```python
class DiffContentResponse(BaseModel)
```

<a id="interface-DiffFile"></a>

**`DiffFile`** · `src/backend/routes/file_git.py:25-30` · class · ×0 files · ×0 uses

```python
class DiffFile(BaseModel)
```

<a id="interface-DiffStatusResponse"></a>

**`DiffStatusResponse`** · `src/backend/routes/file_git.py:33-35` · class · ×0 files · ×0 uses

```python
class DiffStatusResponse(BaseModel)
```

<a id="interface-FileDiffResponse"></a>

**`FileDiffResponse`** · `src/backend/routes/file_git.py:38-41` · class · ×0 files · ×0 uses

```python
class FileDiffResponse(BaseModel)
```

<a id="interface-WorktreeEntry"></a>

**`WorktreeEntry`** · `src/backend/routes/file_git.py:49-57` · class · ×0 files · ×0 uses

```python
class WorktreeEntry(BaseModel)
```

The counts are null for a worktree the sidebar does not show, whose status is not read.

<a id="interface-WorktreeListResponse"></a>

**`WorktreeListResponse`** · `src/backend/routes/file_git.py:60-65` · class · ×0 files · ×0 uses

```python
class WorktreeListResponse(BaseModel)
```

<a id="interface-create_worktree"></a>

**`create_worktree`** · `src/backend/routes/file_git.py:169-173` · function · ×0 files · ×0 uses

```python
def create_worktree(body: CreateWorktreeBody, roots: FileRoots = Depends(get_file_roots)) -> RootFile
```

Pull *base* and branch a new worktree off it, `name` is the branch.

<a id="interface-default_worktree"></a>

**`default_worktree`** · `src/backend/routes/file_git.py:177-181` · function · ×0 files · ×0 uses

```python
def default_worktree(body: DefaultWorktreeBody, roots: FileRoots = Depends(get_file_roots)) -> RootFile
```

Open the inferred default branch, creating its checkout only when needed.

<a id="interface-delete_worktree_branch"></a>

**`delete_worktree_branch`** · `src/backend/routes/file_git.py:195-201` · function · ×0 files · ×0 uses

```python
def delete_worktree_branch(
    root: str = Query(...), branch: str = Query(...), force: bool = Query(default=False), roots: FileRoots = Depends(get_file_roots),
) -> dict[str, bool]
```

Delete a local branch. 409 when it is not fully merged and *force* is off.

<a id="interface-list_changed_files"></a>

**`list_changed_files`** · `src/backend/routes/file_git.py:102-117` · function · ×0 files · ×0 uses

```python
def list_changed_files(
    root: str = Query(...), counts: bool = Query(True), roots: FileRoots = Depends(get_file_roots),
) -> DiffStatusResponse
```

Files of the git working tree at *root* that differ from HEAD; `counts=false` skips line counts and stamps.

<a id="interface-list_worktrees"></a>

**`list_worktrees`** · `src/backend/routes/file_git.py:140-165` · function · ×0 files · ×0 uses

```python
def list_worktrees(
    root: str = Query(...), checkout: str | None = Query(None), roots: FileRoots = Depends(get_file_roots),
) -> WorktreeListResponse
```

Worktrees of the clone mounted at *root*.

Uncommitted files and commits ahead/behind the base are read only for the worktrees the sidebar shows:
the clone, the default branch's checkout, file mounts and *checkout*, the one the page has selected.

<a id="interface-read_diff_content"></a>

**`read_diff_content`** · `src/backend/routes/file_git.py:130-136` · function · ×0 files · ×0 uses

```python
def read_diff_content(
    root: str = Query(...), path: str = Query(...), roots: FileRoots = Depends(get_file_roots),
) -> DiffContentResponse
```

HEAD and working-tree text of *path* (relative to *root*) for the native Neovim diff.

<a id="interface-read_file_diff"></a>

**`read_file_diff`** · `src/backend/routes/file_git.py:121-126` · function · ×0 files · ×0 uses

```python
def read_file_diff(root: str = Query(...), path: str = Query(...), roots: FileRoots = Depends(get_file_roots)) -> FileDiffResponse
```

Unified patch of *path* (relative to *root*) against HEAD, `supported=false` for binary or oversized files.

<a id="interface-remove_worktree"></a>

**`remove_worktree`** · `src/backend/routes/file_git.py:185-191` · function · ×0 files · ×0 uses

```python
def remove_worktree(
    root: str = Query(...), path: str = Query(...), force: bool = Query(default=False), roots: FileRoots = Depends(get_file_roots),
) -> dict[str, bool]
```

Remove a worktree, keeping its branch. 409 when it holds uncommitted changes and *force* is off.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/file_git.py:19` · constant · ×0 files · ×0 uses

```python
router
```
