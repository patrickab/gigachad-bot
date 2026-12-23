# `packages/memory-store/ts/repo_map/render/pages.ts`

Build every rendered page of a repository's map from one RepositorySnapshot; pure, no I/O.

## Directory

- [`packages/memory-store/ts/repo_map/render/`](../render.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/index.ts`](../analysis/index.ts.md)
- [`packages/memory-store/ts/repo_map/notes/render.ts`](../notes/render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](../views/render.ts.md)
- [`packages/memory-store/ts/repo_map/views/types.ts`](../views/types.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/render/render.ts`](render.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderedPagesOf`](#interface-renderedPagesOf) | function | ×1 | ×1 | Every page of the map: `module-map.md`, one per other directory and one per file, keyed by path relative to the output… | `packages/memory-store/ts/repo_map/render/pages.ts:94-102` |

<a id="interface-renderedPagesOf"></a>

**`renderedPagesOf`** · `packages/memory-store/ts/repo_map/render/pages.ts:94-102` · function · ×1 files · ×1 uses

```ts
export function renderedPagesOf(snapshot: RepositorySnapshot): Map<string, string>
```

Every page of the map: `module-map.md`, one per other directory and one per file, keyed by path relative to the output directory.
