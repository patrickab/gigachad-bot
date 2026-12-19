# `ts/render/pages.ts`

Builds every rendered markdown page of a repository's map from one snapshot.

Pure and location-free: no version, author, time, stale reason, content hash or absolute path appears, so the same map renders to byte-identical files.

Consumes:
- RepositorySnapshot (ts/notes/types.ts)
- repositoryIndexOf, directoryMapViewOf, interfacesOfFile (ts/views/views.ts)
- interfaceLocation (ts/views/render.ts)
- noteLines (ts/notes/render.ts)
- languageOf (ts/analysis)

Provides:
- renderedPagesOf(snapshot) -> Map<page path, text>

Invariants:
- Root page is `module-map.md`; directory `<d>` is `map/<d>.md`; file `<f>` is `map/<f>.md`
- Only module-map.md draws the tree; ties sort by code unit
- Links are relative, percent-encoded and outside code blocks; a path without page has no link
- A description is shown only when it adds to the one line
- Interface docs are cut after 40 lines; a file page anchors entries as `interface-<name>`
- Signatures are fenced with the unit's codeFence; a file without a grammar offering interfaces throws

## Directory

- [`ts/render/`](../render.md)

## Imports

- [`ts/analysis/index.ts`](../analysis/index.ts.md)
- [`ts/notes/render.ts`](../notes/render.ts.md)
- [`ts/notes/types.ts`](../notes/types.ts.md)
- [`ts/types.ts`](../types.ts.md)
- [`ts/views/render.ts`](../views/render.ts.md)
- [`ts/views/types.ts`](../views/types.ts.md)
- [`ts/views/views.ts`](../views/views.ts.md)

## Imported by

- [`ts/render/render.ts`](render.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderedPagesOf`](#interface-renderedPagesOf) | function | ×1 | ×1 | Every page of the map: `module-map.md`, one per other directory and one per file, keyed by path relative to the output… | `ts/render/pages.ts:93-101` |

<a id="interface-renderedPagesOf"></a>

**`renderedPagesOf`** · `ts/render/pages.ts:93-101` · function · ×1 files · ×1 uses

```ts
export function renderedPagesOf(snapshot: RepositorySnapshot): Map<string, string>
```

Every page of the map: `module-map.md`, one per other directory and one per file, keyed by path relative to the output directory.
