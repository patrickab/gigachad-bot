# `packages/memory-store/ts/repo_map/render/pages.ts`

Builds the text of every markdown page of a repository's rendered map: the module map, one per directory and file.

Turns one read of the map into the human-readable pages under the output directory (by default `.docs`), without touching the disk. The render step hands the result to a sync that writes only what changed, so the pages contain nothing that differs between two renders of the same map.

Consumes:
- One repository snapshot: directories with overviews, files with notes, and the interface rows (exported names with their importers)
- The map view projections decide what a directory shows and in which order interface rows come; those rows are not filtered or re-sorted here
- The language table gives the code-fence tag for each signature

Provides:
- Page paths relative to the output directory mapped to whole page texts: root is `module-map.md`, any other path `<p>` is `map/<p>.md`
- Links between pages, relative to the linking page and percent-encoded; a path without a page is written without a link

Invariants:
- Pages hold no version, author, time, stale reason, content hash, stale or check marker, or absolute path, so an unchanged map renders byte-identical
- Only `module-map.md` draws a tree; a directory page lists its direct children in one table
- Interface anchors `interface-<name>` exist on file pages only, where names are unique; directory pages link to them

Facts:
- The header comment says where-to-change rows are shown nowhere, but the overview block renders them under `## Where to change`
- A free-prose overview shows its whole text without a separate one-line summary, because that line is its first paragraph
- A description equal to the summary apart from case, whitespace and trailing punctuation is dropped
- Interface rows of a file whose language has no grammar make the render throw when they carry a signature
- Doc comments are cut after 40 lines per interface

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
