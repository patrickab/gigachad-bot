# `packages/memory-store/ts/repo_map/analysis/extract.ts`

Parses one source file and lifts out its definitions, imports and how often each imported name is used.

This is the language-neutral half of source analysis: a language unit (the per-language set of queries and small functions) says what to look for, and this file interprets the answers the same way for every language. Its result still holds imports as written; a later step maps them to files.

Consumes:
- The capture and property names defined in the language unit contract
- Shared compiled queries and grammars, which it must not free

Provides:
- A JSON-serialisable result that depends on the text and the language unit alone, so it can be cached and sent between threads

Invariants:
- No language name decides anything here: a language difference belongs in its unit
- The syntax tree is freed before the function returns, also when it throws

Facts:
- The parse cache keys a result by a hash of the sources under `analysis/`, so a change here needs no version number
- A file with errors is parsed once more when its unit offers a readable stand-in text, and that tree counts only when it has no errors
- The Rust grammar ends a `///` comment behind its line break, so a comment's last row is not simply its end row; ignoring that loses the documentation above definitions
- A query pattern lacking a required capture throws, so a broken unit query surfaces as an error on the calling thread; on a parse worker the pool turns the error into an empty `failed` result
- A file with syntax errors is still read and marked `errors`; in this file only a missing tree gives an empty `failed` result, while the worker pool also gives one for a crash or a thrown error
- A definition that neither its language unit marks as offered nor a local export list names is dropped, so it never reaches the map
- A name in a local export list that an import binds becomes a hand-on of that import and a definition of unknown kind
- Use counts skip references shadowed by a local of an enclosing scope; the file's top level is no such scope

## Directory

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/grammars.ts`](grammars.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](languages/unit.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/cache.ts`](cache.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/pool.ts`](pool.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/resolve.ts`](resolve.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/worker.ts`](worker.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Extraction`](#interface-Extraction) | interface | ×3 | ×17 |  | `packages/memory-store/ts/repo_map/analysis/extract.ts:44-50` |
| [`extract`](#interface-extract) | function | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/extract.ts:67-105` |
| [`ExtractedImport`](#interface-ExtractedImport) | interface | ×1 | ×6 | One import statement as written, before resolution. | `packages/memory-store/ts/repo_map/analysis/extract.ts:28-42` |
| [`FAILED_EXTRACTION`](#interface-FAILED_EXTRACTION) | constant | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/extract.ts:52` |
| [`ExtractedName`](#interface-ExtractedName) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/extract.ts:11-18` |
| [`HandedOnName`](#interface-HandedOnName) | interface | ×0 | ×0 | A re-exported name; `name` null = the whole module (`export *`, a namespace binding). | `packages/memory-store/ts/repo_map/analysis/extract.ts:21-25` |

<a id="interface-Extraction"></a>

**`Extraction`** · `packages/memory-store/ts/repo_map/analysis/extract.ts:44-50` · interface · ×3 files · ×17 uses

```ts
export interface Extraction
```

<a id="interface-extract"></a>

**`extract`** · `packages/memory-store/ts/repo_map/analysis/extract.ts:67-105` · function · ×2 files · ×2 uses

```ts
export async function extract(content: string, unit: LanguageUnit): Promise<Extraction>
```

<a id="interface-ExtractedImport"></a>

**`ExtractedImport`** · `packages/memory-store/ts/repo_map/analysis/extract.ts:28-42` · interface · ×1 files · ×6 uses

```ts
export interface ExtractedImport
```

One import statement as written, before resolution.

<a id="interface-FAILED_EXTRACTION"></a>

**`FAILED_EXTRACTION`** · `packages/memory-store/ts/repo_map/analysis/extract.ts:52` · constant · ×1 files · ×2 uses

```ts
export const FAILED_EXTRACTION: Extraction
```

<a id="interface-ExtractedName"></a>

**`ExtractedName`** · `packages/memory-store/ts/repo_map/analysis/extract.ts:11-18` · interface · ×0 files · ×0 uses

```ts
export interface ExtractedName
```

<a id="interface-HandedOnName"></a>

**`HandedOnName`** · `packages/memory-store/ts/repo_map/analysis/extract.ts:21-25` · interface · ×0 files · ×0 uses

```ts
export interface HandedOnName
```

A re-exported name; `name` null = the whole module (`export *`, a namespace binding).
