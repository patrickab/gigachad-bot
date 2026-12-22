# `packages/memory-store/ts/repo_map/analysis/extract.ts`

The per-file pass: text + language unit -> extraction. The only code that holds a syntax tree.

## Directory

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/grammars.ts`](grammars.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](languages/unit.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/cache.ts`](cache.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/fixtures/faulty-worker.ts`](fixtures/faulty-worker.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/pool.ts`](pool.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/resolve.ts`](resolve.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/worker.ts`](worker.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Extraction`](#interface-Extraction) | interface | ×3 | ×18 |  | `packages/memory-store/ts/repo_map/analysis/extract.ts:47-53` |
| [`extract`](#interface-extract) | function | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/analysis/extract.ts:71-109` |
| [`ExtractedImport`](#interface-ExtractedImport) | interface | ×1 | ×6 | One import statement as written, before resolution. | `packages/memory-store/ts/repo_map/analysis/extract.ts:33-45` |
| [`ExtractedName`](#interface-ExtractedName) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/extract.ts:16-23` |
| [`HandedOnName`](#interface-HandedOnName) | interface | ×0 | ×0 | A name an import's module is handed on as; `name` null = the whole module (`export *`, a namespace binding). | `packages/memory-store/ts/repo_map/analysis/extract.ts:26-30` |

<a id="interface-Extraction"></a>

**`Extraction`** · `packages/memory-store/ts/repo_map/analysis/extract.ts:47-53` · interface · ×3 files · ×18 uses

```ts
export interface Extraction
```

<a id="interface-extract"></a>

**`extract`** · `packages/memory-store/ts/repo_map/analysis/extract.ts:71-109` · function · ×3 files · ×3 uses

```ts
export async function extract(content: string, unit: LanguageUnit): Promise<Extraction>
```

<a id="interface-ExtractedImport"></a>

**`ExtractedImport`** · `packages/memory-store/ts/repo_map/analysis/extract.ts:33-45` · interface · ×1 files · ×6 uses

```ts
export interface ExtractedImport
```

One import statement as written, before resolution.

<a id="interface-ExtractedName"></a>

**`ExtractedName`** · `packages/memory-store/ts/repo_map/analysis/extract.ts:16-23` · interface · ×0 files · ×0 uses

```ts
export interface ExtractedName
```

<a id="interface-HandedOnName"></a>

**`HandedOnName`** · `packages/memory-store/ts/repo_map/analysis/extract.ts:26-30` · interface · ×0 files · ×0 uses

```ts
export interface HandedOnName
```

A name an import's module is handed on as; `name` null = the whole module (`export *`, a namespace binding).
