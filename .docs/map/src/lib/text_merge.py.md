# `src/lib/text_merge.py`

Three-way text merge through `git merge-file`, conflicting hunks take the other side's text.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/lib/neovim_session.py`](neovim_session.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TextMergeError`](#interface-TextMergeError) | class | ×1 | ×2 | `git` is missing or `git merge-file` failed. | `src/lib/text_merge.py:12-13` |
| [`merge_theirs`](#interface-merge_theirs) | function | ×1 | ×3 | Merge *ours* and *theirs* edits of *base*, a conflict resolves to *theirs* (`git merge-file -p --theirs`). | `src/lib/text_merge.py:16-38` |

<a id="interface-TextMergeError"></a>

**`TextMergeError`** · `src/lib/text_merge.py:12-13` · class · ×1 files · ×2 uses

```python
class TextMergeError(RuntimeError)
```

`git` is missing or `git merge-file` failed.

<a id="interface-merge_theirs"></a>

**`merge_theirs`** · `src/lib/text_merge.py:16-38` · function · ×1 files · ×3 uses

```python
def merge_theirs(base: str, ours: str, theirs: str) -> str
```

Merge *ours* and *theirs* edits of *base*, a conflict resolves to *theirs* (`git merge-file -p --theirs`).

Non-empty texts get a final newline first, so a last line that only gained or lost one is not an edit.
