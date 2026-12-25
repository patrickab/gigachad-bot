# `src/lib/text_merge.py`

Merges two edited versions of a text with their common original; on a conflict the other side wins or it is refused.

Consumes:
- The git command on the host, which needs no repository for this

Provides:
- A merged text without conflict markers, from a merge that settles conflicts for the other side or from one that raises on them
- One error type when git is missing, fails or exceeds 10 s, apart from the one for a conflict

Facts:
- In the merge that settles conflicts the argument order decides who wins: conflicting parts of the first edited version are lost without notice
- Non-empty texts gain a final newline before the merge; the settling merge keeps it, the refusing one restores the final newline or its absence from the side that changed it
- Changes to neighbouring lines count as a conflict

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/file_roots.py`](../backend/routes/file_roots.py.md)
- [`src/lib/disk_files.py`](disk_files.py.md)
- [`src/lib/neovim_session.py`](neovim_session.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TextMergeError`](#interface-TextMergeError) | class | ×2 | ×3 | `git` is missing or `git merge-file` failed. | `src/lib/text_merge.py:19-20` |
| [`TextMergeConflict`](#interface-TextMergeConflict) | class | ×1 | ×1 | Both sides changed the same lines. | `src/lib/text_merge.py:23-24` |
| [`merge_separate`](#interface-merge_separate) | function | ×1 | ×1 | Merge *ours* and *theirs* edits of *base*, TextMergeConflict when they touch each other. | `src/lib/text_merge.py:36-45` |
| [`merge_theirs`](#interface-merge_theirs) | function | ×1 | ×3 | Merge *ours* and *theirs* edits of *base*, a conflict resolves to *theirs* (`git merge-file -p --theirs`). | `src/lib/text_merge.py:27-33` |

<a id="interface-TextMergeError"></a>

**`TextMergeError`** · `src/lib/text_merge.py:19-20` · class · ×2 files · ×3 uses

```python
class TextMergeError(RuntimeError)
```

`git` is missing or `git merge-file` failed.

<a id="interface-TextMergeConflict"></a>

**`TextMergeConflict`** · `src/lib/text_merge.py:23-24` · class · ×1 files · ×1 uses

```python
class TextMergeConflict(Exception)
```

Both sides changed the same lines.

<a id="interface-merge_separate"></a>

**`merge_separate`** · `src/lib/text_merge.py:36-45` · function · ×1 files · ×1 uses

```python
def merge_separate(base: str, ours: str, theirs: str) -> str
```

Merge *ours* and *theirs* edits of *base*, TextMergeConflict when they touch each other.

The final newline is no part of the lines compared: it is there or missing as in *ours* if that changed it, else as in *theirs*.

<a id="interface-merge_theirs"></a>

**`merge_theirs`** · `src/lib/text_merge.py:27-33` · function · ×1 files · ×3 uses

```python
def merge_theirs(base: str, ours: str, theirs: str) -> str
```

Merge *ours* and *theirs* edits of *base*, a conflict resolves to *theirs* (`git merge-file -p --theirs`).

Non-empty texts get a final newline first, so a last line that only gained or lost one is not an edit.
