# `src/lib/host_files/git_diff.py`

Computes a folder's uncommitted git changes for the diff viewer: changed files, line counts, patches and both versions.

The comparison is always between the last commit and the working files, staged or not. It covers new files, renames and repositories without a commit, which plain `git diff` leaves out.

Consumes:
- `git status` porcelain, `git diff`, `git rev-parse` and `git cat-file` output of the folder's repository

Provides:
- Changed files at or below a folder with a simple status, paths relative to that folder
- A unified patch or added/removed counts per file
- A stamp per file that changes with the file's time or size and when HEAD moves to another commit, by which the diff viewer decides to fetch a patch again
- The committed and the working text of one file for an editable diff, with a stated reason when that is impossible

Invariants:
- Editable diffs refuse files above 1 MB, binary files and non-UTF-8 files; patches leave out binary files, and the 1 MB limit applies to the file when it is untracked or added before the first commit, else to the patch
- Editable diffs refuse paths that leave the folder or pass through a symlink

Facts:
- A patch shows bytes that are not UTF-8 as replacement characters, while file listings raise on them
- The stamp needs the HEAD commit: a partial commit or a soft or mixed reset changes a file's patch without writing the file
- A deleted file's stamp is the HEAD commit alone, empty before the first commit
- Limiting the status to one file hides staged renames, so a file that looks added triggers a full scan
- Not being in a git repository gives None from the file list, which differs from an empty list of changes
- A patch of None can mean unchanged, binary, too large or a failed `git diff`; a failed `git status` raises `GitError`
- A failed read of HEAD counts as a repository without a commit
- An empty file that is untracked, or added before the first commit, gets a patch with one empty added line, while its line count says zero
- Files without a HEAD to compare to are turned into a hand-built patch that adds the whole content

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/foundation/git.py`](../foundation/git.py.md)

## Imported by

- [`src/backend/routes/file_git.py`](../../backend/routes/file_git.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChangeStatus`](#interface-ChangeStatus) | constant | ×0 | ×0 |  | `src/lib/host_files/git_diff.py:16` |
| [`ChangedFile`](#interface-ChangedFile) | class | ×0 | ×0 | *path* is relative to the inspected directory, *original_path* is set for renames. | `src/lib/host_files/git_diff.py:21-26` |
| [`MAX_DIFF_BYTES`](#interface-MAX_DIFF_BYTES) | constant | ×0 | ×0 |  | `src/lib/host_files/git_diff.py:14` |
| [`UnsupportedDiffContent`](#interface-UnsupportedDiffContent) | class | ×0 | ×0 | The file cannot be edited in a native diff (outside the mount, deleted, binary, oversized, not UTF-8). | `src/lib/host_files/git_diff.py:216-217` |
| [`changed_files`](#interface-changed_files) | function | ×0 | ×0 | Changed files at or below *directory*, None when it is not inside a git repository. | `src/lib/host_files/git_diff.py:66-86` |
| [`file_contents`](#interface-file_contents) | function | ×0 | ×0 | ``(HEAD content, working content)`` of one regular file below *directory*. | `src/lib/host_files/git_diff.py:278-301` |
| [`file_patch`](#interface-file_patch) | function | ×0 | ×0 | Unified patch of one changed file against HEAD, None when it is unchanged, binary or too large. | `src/lib/host_files/git_diff.py:129-150` |
| [`file_stamp`](#interface-file_stamp) | function | ×0 | ×0 | Fingerprint of a file's patch against the commit *head*, lets clients spot content edits and a moved HEAD. | `src/lib/host_files/git_diff.py:161-167` |
| [`head_commit`](#interface-head_commit) | function | ×0 | ×0 | Commit id of HEAD, empty when the repository has no commit yet. | `src/lib/host_files/git_diff.py:153-158` |
| [`line_counts`](#interface-line_counts) | function | ×0 | ×0 | ``{path: (added, removed)}`` of *files* against HEAD, one git call for all tracked files. | `src/lib/host_files/git_diff.py:197-213` |

<a id="interface-ChangeStatus"></a>

**`ChangeStatus`** · `src/lib/host_files/git_diff.py:16` · constant · ×0 files · ×0 uses

```python
ChangeStatus
```

<a id="interface-ChangedFile"></a>

**`ChangedFile`** · `src/lib/host_files/git_diff.py:21-26` · class · ×0 files · ×0 uses

```python
class ChangedFile
```

*path* is relative to the inspected directory, *original_path* is set for renames.

<a id="interface-MAX_DIFF_BYTES"></a>

**`MAX_DIFF_BYTES`** · `src/lib/host_files/git_diff.py:14` · constant · ×0 files · ×0 uses

```python
MAX_DIFF_BYTES
```

<a id="interface-UnsupportedDiffContent"></a>

**`UnsupportedDiffContent`** · `src/lib/host_files/git_diff.py:216-217` · class · ×0 files · ×0 uses

```python
class UnsupportedDiffContent(ValueError)
```

The file cannot be edited in a native diff (outside the mount, deleted, binary, oversized, not UTF-8).

<a id="interface-changed_files"></a>

**`changed_files`** · `src/lib/host_files/git_diff.py:66-86` · function · ×0 files · ×0 uses

```python
def changed_files(directory: Path, only: str | None = None, repository: Path | None = None) -> list[ChangedFile] | None
```

Changed files at or below *directory*, None when it is not inside a git repository.

- *only* limits the scan to one file below *directory*, but then git cannot pair a staged rename
- *repository* is the already known top level of *directory*'s repository, saving the git call that finds it

<a id="interface-file_contents"></a>

**`file_contents`** · `src/lib/host_files/git_diff.py:278-301` · function · ×0 files · ×0 uses

```python
def file_contents(directory: Path, relative_path: str) -> tuple[str, str]
```

``(HEAD content, working content)`` of one regular file below *directory*.

The baseline is empty for untracked files and unborn HEAD, and follows renames to the original path.
Raises UnsupportedDiffContent for paths escaping *directory* (including through symlinks), deleted,
binary, non-UTF-8 or oversized files.

<a id="interface-file_patch"></a>

**`file_patch`** · `src/lib/host_files/git_diff.py:129-150` · function · ×0 files · ×0 uses

```python
def file_patch(directory: Path, relative_path: str) -> tuple[ChangeStatus, str] | None
```

Unified patch of one changed file against HEAD, None when it is unchanged, binary or too large.

<a id="interface-file_stamp"></a>

**`file_stamp`** · `src/lib/host_files/git_diff.py:161-167` · function · ×0 files · ×0 uses

```python
def file_stamp(directory: Path, relative_path: str, head: str) -> str
```

Fingerprint of a file's patch against the commit *head*, lets clients spot content edits and a moved HEAD.

<a id="interface-head_commit"></a>

**`head_commit`** · `src/lib/host_files/git_diff.py:153-158` · function · ×0 files · ×0 uses

```python
def head_commit(directory: Path) -> str
```

Commit id of HEAD, empty when the repository has no commit yet.

<a id="interface-line_counts"></a>

**`line_counts`** · `src/lib/host_files/git_diff.py:197-213` · function · ×0 files · ×0 uses

```python
def line_counts(directory: Path, files: list[ChangedFile], head: str) -> dict[str, tuple[int, int]]
```

``{path: (added, removed)}`` of *files* against HEAD, one git call for all tracked files.

*head* is the directory's `head_commit`, empty before the first commit.
