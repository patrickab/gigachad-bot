# `src/lib/host_files/git_diff.py`

Computes a folder's uncommitted git changes for the diff viewer: changed files, line counts, patches and both versions.

The comparison is always between the last commit and the working files, staged or not. It covers new files, renames and repositories without a commit, which plain `git diff` leaves out.

Consumes:
- `git status` porcelain, `git diff`, `git rev-parse` and `git cat-file` output of the folder's repository

Provides:
- Changed files at or below a folder with a simple status, paths relative to that folder
- The work tree's top and HEAD commit of a folder from one git call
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
| [`ChangedFile`](#interface-ChangedFile) | class | ×0 | ×0 | A changed file, its path relative to the inspected directory. *original_path* is set for renames. | `src/lib/host_files/git_diff.py:21-26` |
| [`Checkout`](#interface-Checkout) | class | ×0 | ×0 | The top of a work tree and its HEAD commit, empty before the first commit. | `src/lib/host_files/git_diff.py:44-48` |
| [`FileContents`](#interface-FileContents) | class | ×0 | ×0 |  | `src/lib/host_files/git_diff.py:39-41` |
| [`FilePatch`](#interface-FilePatch) | class | ×0 | ×0 |  | `src/lib/host_files/git_diff.py:29-31` |
| [`LineCounts`](#interface-LineCounts) | class | ×0 | ×0 |  | `src/lib/host_files/git_diff.py:34-36` |
| [`MAX_DIFF_BYTES`](#interface-MAX_DIFF_BYTES) | constant | ×0 | ×0 |  | `src/lib/host_files/git_diff.py:14` |
| [`UnsupportedDiffContent`](#interface-UnsupportedDiffContent) | class | ×0 | ×0 | The file cannot be compared as text: outside the folder, deleted, binary, too large or not UTF-8. | `src/lib/host_files/git_diff.py:258-259` |
| [`changed_files`](#interface-changed_files) | function | ×0 | ×0 | Changed files at or below *directory*, None when it is not inside a git repository. | `src/lib/host_files/git_diff.py:110-130` |
| [`checkout_of`](#interface-checkout_of) | function | ×0 | ×0 | The work tree that holds *directory*, and its HEAD commit, None outside one. | `src/lib/host_files/git_diff.py:96-107` |
| [`file_contents`](#interface-file_contents) | function | ×0 | ×0 | The text of one file below *directory* at HEAD and now. UnsupportedDiffContent when there is no text to show. | `src/lib/host_files/git_diff.py:319-340` |
| [`file_patch`](#interface-file_patch) | function | ×0 | ×0 | Unified patch of one changed file against HEAD, None when it is unchanged, binary or too large. | `src/lib/host_files/git_diff.py:173-194` |
| [`file_stamp`](#interface-file_stamp) | function | ×0 | ×0 | A fingerprint that changes when the file is written or *head*, the commit it is compared with, is another. | `src/lib/host_files/git_diff.py:205-211` |
| [`head_commit`](#interface-head_commit) | function | ×0 | ×0 | Commit id of HEAD, empty when the repository has no commit yet. | `src/lib/host_files/git_diff.py:197-202` |
| [`line_counts`](#interface-line_counts) | function | ×0 | ×0 | The counts against HEAD by path, without files that have no text diff. *head* is the directory's `head_commit`. | `src/lib/host_files/git_diff.py:242-255` |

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

A changed file, its path relative to the inspected directory. *original_path* is set for renames.

<a id="interface-Checkout"></a>

**`Checkout`** · `src/lib/host_files/git_diff.py:44-48` · class · ×0 files · ×0 uses

```python
class Checkout(NamedTuple)
```

The top of a work tree and its HEAD commit, empty before the first commit.

<a id="interface-FileContents"></a>

**`FileContents`** · `src/lib/host_files/git_diff.py:39-41` · class · ×0 files · ×0 uses

```python
class FileContents(NamedTuple)
```

<a id="interface-FilePatch"></a>

**`FilePatch`** · `src/lib/host_files/git_diff.py:29-31` · class · ×0 files · ×0 uses

```python
class FilePatch(NamedTuple)
```

<a id="interface-LineCounts"></a>

**`LineCounts`** · `src/lib/host_files/git_diff.py:34-36` · class · ×0 files · ×0 uses

```python
class LineCounts(NamedTuple)
```

<a id="interface-MAX_DIFF_BYTES"></a>

**`MAX_DIFF_BYTES`** · `src/lib/host_files/git_diff.py:14` · constant · ×0 files · ×0 uses

```python
MAX_DIFF_BYTES
```

<a id="interface-UnsupportedDiffContent"></a>

**`UnsupportedDiffContent`** · `src/lib/host_files/git_diff.py:258-259` · class · ×0 files · ×0 uses

```python
class UnsupportedDiffContent(ValueError)
```

The file cannot be compared as text: outside the folder, deleted, binary, too large or not UTF-8.

<a id="interface-changed_files"></a>

**`changed_files`** · `src/lib/host_files/git_diff.py:110-130` · function · ×0 files · ×0 uses

```python
def changed_files(directory: Path, only: str | None = None, repository: Path | None = None) -> list[ChangedFile] | None
```

Changed files at or below *directory*, None when it is not inside a git repository.

- *only* limits the answer to one file below *directory*, but shows a staged rename as an added file
- *repository* is the top of *directory*'s repository, looked up when not given

<a id="interface-checkout_of"></a>

**`checkout_of`** · `src/lib/host_files/git_diff.py:96-107` · function · ×0 files · ×0 uses

```python
def checkout_of(directory: Path) -> Checkout | None
```

The work tree that holds *directory*, and its HEAD commit, None outside one.

<a id="interface-file_contents"></a>

**`file_contents`** · `src/lib/host_files/git_diff.py:319-340` · function · ×0 files · ×0 uses

```python
def file_contents(directory: Path, relative_path: str) -> FileContents
```

The text of one file below *directory* at HEAD and now. UnsupportedDiffContent when there is no text to show.

The HEAD text is empty when the file is new there, and that of the original path for a staged rename.

<a id="interface-file_patch"></a>

**`file_patch`** · `src/lib/host_files/git_diff.py:173-194` · function · ×0 files · ×0 uses

```python
def file_patch(directory: Path, relative_path: str) -> FilePatch | None
```

Unified patch of one changed file against HEAD, None when it is unchanged, binary or too large.

<a id="interface-file_stamp"></a>

**`file_stamp`** · `src/lib/host_files/git_diff.py:205-211` · function · ×0 files · ×0 uses

```python
def file_stamp(directory: Path, relative_path: str, head: str) -> str
```

A fingerprint that changes when the file is written or *head*, the commit it is compared with, is another.

<a id="interface-head_commit"></a>

**`head_commit`** · `src/lib/host_files/git_diff.py:197-202` · function · ×0 files · ×0 uses

```python
def head_commit(directory: Path) -> str
```

Commit id of HEAD, empty when the repository has no commit yet.

<a id="interface-line_counts"></a>

**`line_counts`** · `src/lib/host_files/git_diff.py:242-255` · function · ×0 files · ×0 uses

```python
def line_counts(directory: Path, files: list[ChangedFile], head: str) -> dict[str, LineCounts]
```

The counts against HEAD by path, without files that have no text diff. *head* is the directory's `head_commit`.
