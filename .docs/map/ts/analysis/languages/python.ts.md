# `ts/analysis/languages/python.ts`

Language unit for Python: queries, export rule, docstrings and import resolution.

Data and small pure functions the generic analysis layer runs; it parses nothing itself.

Consumes:
- LanguageUnit and ImportResolution shapes (unit.ts)
- tree-sitter python grammar node names via queries

Provides:
- pythonUnit

Invariants:
- Every top-level binding is offered to other files; `exported` is true for names not starting with `_` or listed in `__all__`, and an import-bound name only when `__all__` lists it
- A from-import hands on what it binds, so its names are both used and re-exported
- `from pkg import a` takes pkg/a.py whole when it exists, else the name a of pkg
- Module a.b resolves to a/b.py then a/b/__init__.py; absolute modules try the repository root then each directory down to the importing file; one leading dot is the file's directory
- Documentation is the docstring opening the body; f- and b-prefixed strings are not docstrings

Facts:
- Unit version is 4; bump it whenever queries or functions change an extraction

## Directory

- [`ts/analysis/languages/`](../languages.md)

## Imports

- [`ts/analysis/languages/unit.ts`](unit.ts.md)
- [`ts/notes/types.ts`](../../notes/types.ts.md)

## Imported by

- [`ts/analysis/languages/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pythonUnit`](#interface-pythonUnit) | constant | ×1 | ×1 |  | `ts/analysis/languages/python.ts:148-158` |

<a id="interface-pythonUnit"></a>

**`pythonUnit`** · `ts/analysis/languages/python.ts:148-158` · constant · ×1 files · ×1 uses

```ts
export const pythonUnit: LanguageUnit
```
