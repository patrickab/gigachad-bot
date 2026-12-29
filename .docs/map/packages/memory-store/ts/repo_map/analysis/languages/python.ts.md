# `packages/memory-store/ts/repo_map/analysis/languages/python.ts`

Teaches source analysis to read Python: its definitions, imports, docstrings and module lookup.

Consumes:
- The Python tree-sitter grammar's node names, which the queries are written against

Provides:
- Candidate files for a Python import, without reading any project configuration

Facts:
- Top-level functions, classes, assignments to a single plain name, from-import names and `import m as a` aliases are offered to other files, since Python can import any of them; private and imported names are marked as not exported unless `__all__` lists them. Tuple assignments and plain `import m` are not listed
- Definitions inside a top-level `if` or `try` are not seen; imports are found at any depth
- Absolute imports try the repository root first, then each directory down to the file's own, then the `src` directory inside each, nearest first
- The `src` step is what lets tests import `src/lib/x.py` as `lib.x`
- A from-import both uses its names and hands them on, so the importing module counts as a re-exporter
- `__all__` counts only as a literal list or tuple of strings

## Directory

- [`packages/memory-store/ts/repo_map/analysis/languages/`](../languages.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/languages/comments.ts`](comments.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](unit.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../../paths.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/languages/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pythonUnit`](#interface-pythonUnit) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/languages/python.ts:125-134` |

<a id="interface-pythonUnit"></a>

**`pythonUnit`** · `packages/memory-store/ts/repo_map/analysis/languages/python.ts:125-134` · constant · ×1 files · ×1 uses

```ts
export const pythonUnit: LanguageUnit
```
