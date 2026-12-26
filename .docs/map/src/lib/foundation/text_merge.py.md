# `src/lib/foundation/text_merge.py`

Merges two edited versions of a text with their original, and decides what a save made from an older text stores.

Consumes:
- The git command on the host, which needs no repository for this

Provides:
- A merged text without conflict markers, from a merge that settles conflicts for the other side or from one that raises on them
- The one rule for a write over a base: write, merge separate changes, or raise a conflict
- One error type when git is missing, fails or exceeds 10 s, apart from the one for a conflict

Facts:
- In the merge that settles conflicts the argument order decides who wins: conflicting parts of the first edited version are lost without notice
- `.canvas` and `.ipynb` files are one JSON document each and are never merged by the write rule; the two merge functions do not check this
- The write rule stores the new content when there is no base, nothing is stored, or the stored text equals the base or the content
- Non-empty texts gain a final newline before the merge; the settling merge keeps it, the refusing one restores the final newline or its absence from the side that changed it
- Changes to neighbouring lines count as a conflict

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/backend/routes/architecture.py`](../../backend/routes/architecture.py.md)
- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/file_roots.py`](../../backend/routes/file_roots.py.md)
- [`src/lib/content/document_service.py`](../content/document_service.py.md)
- [`src/lib/host_files/disk_files.py`](../host_files/disk_files.py.md)
- [`src/lib/host_programs/neovim_session.py`](../host_programs/neovim_session.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TextMergeError`](#interface-TextMergeError) | class | ×4 | ×5 | `git` is missing or `git merge-file` failed. | `src/lib/foundation/text_merge.py:23-24` |
| [`TextMergeConflict`](#interface-TextMergeConflict) | class | ×3 | ×3 | Both sides changed the same lines, or a file that is never merged. | `src/lib/foundation/text_merge.py:27-28` |
| [`text_over`](#interface-text_over) | function | ×3 | ×3 | The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*. | `src/lib/foundation/text_merge.py:31-42` |
| [`is_same_text`](#interface-is_same_text) | function | ×1 | ×3 | Whether both texts have the same lines, a missing final newline does not count. | `src/lib/foundation/text_merge.py:45-47` |
| [`merge_theirs`](#interface-merge_theirs) | function | ×1 | ×4 | Merge *ours* and *theirs* edits of *base*, a line both changed or a place both inserted at takes *theirs*. | `src/lib/foundation/text_merge.py:50-56` |
| [`merge_separate`](#interface-merge_separate) | function | ×0 | ×0 | Merge *ours* and *theirs* edits of *base*, TextMergeConflict when they touch each other. | `src/lib/foundation/text_merge.py:59-68` |

<a id="interface-TextMergeError"></a>

**`TextMergeError`** · `src/lib/foundation/text_merge.py:23-24` · class · ×4 files · ×5 uses

```python
class TextMergeError(RuntimeError)
```

`git` is missing or `git merge-file` failed.

<a id="interface-TextMergeConflict"></a>

**`TextMergeConflict`** · `src/lib/foundation/text_merge.py:27-28` · class · ×3 files · ×3 uses

```python
class TextMergeConflict(Exception)
```

Both sides changed the same lines, or a file that is never merged.

<a id="interface-text_over"></a>

**`text_over`** · `src/lib/foundation/text_merge.py:31-42` · function · ×3 files · ×3 uses

```python
def text_over(name: str, content: str, base: str | None, stored: str | None) -> str
```

The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*.

- No *base* or nothing *stored*: *content*
- Changes *stored* got since *base* are merged in, TextMergeConflict when they touch those of *content*
- A file that is never merged raises TextMergeConflict on any such change

<a id="interface-is_same_text"></a>

**`is_same_text`** · `src/lib/foundation/text_merge.py:45-47` · function · ×1 files · ×3 uses

```python
def is_same_text(one: str, other: str) -> bool
```

Whether both texts have the same lines, a missing final newline does not count.

<a id="interface-merge_theirs"></a>

**`merge_theirs`** · `src/lib/foundation/text_merge.py:50-56` · function · ×1 files · ×4 uses

```python
def merge_theirs(base: str, ours: str, theirs: str) -> str
```

Merge *ours* and *theirs* edits of *base*, a line both changed or a place both inserted at takes *theirs*.

Non-empty texts get a final newline first, so a last line that only gained or lost one is not an edit.

<a id="interface-merge_separate"></a>

**`merge_separate`** · `src/lib/foundation/text_merge.py:59-68` · function · ×0 files · ×0 uses

```python
def merge_separate(base: str, ours: str, theirs: str) -> str
```

Merge *ours* and *theirs* edits of *base*, TextMergeConflict when they touch each other.

The final newline is no part of the lines compared: it is there or missing as in *ours* if that changed it, else as in *theirs*.
