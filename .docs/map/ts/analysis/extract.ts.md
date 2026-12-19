# `ts/analysis/extract.ts`

Turns a file's text and its language unit into an extraction of definitions, imports and name uses.

The only code holding a syntax tree. It runs the unit's tree-sitter queries generically, with no language name in it, and frees its tree before returning; the queries are shared ones owned by ts/analysis/grammars.ts.

Consumes:
- LanguageUnit queries and functions (ts/analysis/languages/unit.ts)
- grammar loading, parsing and shared compiled queries from ts/analysis/grammars.ts

Provides:
- extract(content, unit) -> Extraction {outcome, definitions, imports}
- Types Extraction, ExtractedImport, ExtractedName, HandedOnName

Invariants:
- An extraction depends only on text and unit and is JSON serialisable
- The tree is freed before returning, also on throw; queries are never freed here
- Local export lists are joined here: a listed import binding becomes a hand-on, a listed local definition is offered under the listed name, unlisted local definitions are dropped
- Uses exclude ignored nodes and names shadowed by a local in an enclosing scope
- Definition.exported is the unit's isExported over name, listed exports and kind, else true

## Directory

- [`ts/analysis/`](../analysis.md)

## Imports

- [`ts/analysis/grammars.ts`](grammars.ts.md)
- [`ts/analysis/languages/unit.ts`](languages/unit.ts.md)
- [`ts/analysis/types.ts`](types.ts.md)
- [`ts/notes/types.ts`](../notes/types.ts.md)

## Imported by

- [`ts/analysis/cache.ts`](cache.ts.md)
- [`ts/analysis/pool.ts`](pool.ts.md)
- [`ts/analysis/resolve.ts`](resolve.ts.md)
- [`ts/analysis/worker.ts`](worker.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Extraction`](#interface-Extraction) | interface | ×3 | ×18 |  | `ts/analysis/extract.ts:47-53` |
| [`extract`](#interface-extract) | function | ×2 | ×2 |  | `ts/analysis/extract.ts:71-109` |
| [`ExtractedImport`](#interface-ExtractedImport) | interface | ×1 | ×6 | One import statement as written, before resolution. | `ts/analysis/extract.ts:33-45` |
| [`ExtractedName`](#interface-ExtractedName) | interface | ×0 | ×0 |  | `ts/analysis/extract.ts:16-23` |
| [`HandedOnName`](#interface-HandedOnName) | interface | ×0 | ×0 | A name an import's module is handed on as; `name` null = the whole module (`export *`, a namespace binding). | `ts/analysis/extract.ts:26-30` |

<a id="interface-Extraction"></a>

**`Extraction`** · `ts/analysis/extract.ts:47-53` · interface · ×3 files · ×18 uses

```ts
export interface Extraction
```

<a id="interface-extract"></a>

**`extract`** · `ts/analysis/extract.ts:71-109` · function · ×2 files · ×2 uses

```ts
export async function extract(content: string, unit: LanguageUnit): Promise<Extraction>
```

<a id="interface-ExtractedImport"></a>

**`ExtractedImport`** · `ts/analysis/extract.ts:33-45` · interface · ×1 files · ×6 uses

```ts
export interface ExtractedImport
```

One import statement as written, before resolution.

<a id="interface-ExtractedName"></a>

**`ExtractedName`** · `ts/analysis/extract.ts:16-23` · interface · ×0 files · ×0 uses

```ts
export interface ExtractedName
```

<a id="interface-HandedOnName"></a>

**`HandedOnName`** · `ts/analysis/extract.ts:26-30` · interface · ×0 files · ×0 uses

```ts
export interface HandedOnName
```

A name an import's module is handed on as; `name` null = the whole module (`export *`, a namespace binding).
