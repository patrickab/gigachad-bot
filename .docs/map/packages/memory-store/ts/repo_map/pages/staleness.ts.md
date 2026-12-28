# `packages/memory-store/ts/repo_map/pages/staleness.ts`

The one rule that decides whether a directory's overview is out of date, and why.

An overview describes how a directory's parts fit together, so it goes stale when those parts change. The rule compares a fingerprint of the directory taken when the overview was written with one taken now.

Consumes:
- The directory's own files with their header comments, and the overview texts chosen for its child directories in the same tree

Provides:
- The fingerprint stored with each overview version
- The sorted list of stale reasons: files or directories added or removed, headers changed, child overviews replaced; an empty list also marks a version as fitting the tree when one is chosen

Invariants:
- Pure: no file access
- Only content is compared, never commits, so rewriting history with the same content changes nothing

Facts:
- A code change that leaves the header comment alone does not make the overview stale; neither does a new or changed file note
- A child's overview counts by its text: confirming it unchanged leaves the parent current

## Directory

- [`packages/memory-store/ts/repo_map/pages/`](../pages.md)

## Imports

- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](overviews.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](overviews.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](page.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`staleReasons`](#interface-staleReasons) | function | ×2 | ×2 | Why an overview written against `stored` is stale for a directory that now is `current`, by path, then kind; empty =… | `packages/memory-store/ts/repo_map/pages/staleness.ts:53-59` |
| [`pageBaseline`](#interface-pageBaseline) | function | ×1 | ×1 | The baseline of a directory: its own files, and its child directories with the texts of the overviews they show in the… | `packages/memory-store/ts/repo_map/pages/staleness.ts:24-28` |

<a id="interface-staleReasons"></a>

**`staleReasons`** · `packages/memory-store/ts/repo_map/pages/staleness.ts:53-59` · function · ×2 files · ×2 uses

```ts
export function staleReasons(stored: Baseline, current: Baseline): StaleReason[]
```

Why an overview written against `stored` is stale for a directory that now is `current`, by path, then kind; empty = not stale.

<a id="interface-pageBaseline"></a>

**`pageBaseline`** · `packages/memory-store/ts/repo_map/pages/staleness.ts:24-28` · function · ×1 files · ×1 uses

```ts
export function pageBaseline(files: readonly PageFile[], childOverviewTexts: ReadonlyMap<DirectoryPath, string | null>): Baseline
```

The baseline of a directory: its own files, and its child directories with the texts of the overviews they show in the same tree.
