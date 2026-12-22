# `packages/memory-store/ts/repo_map/pages/staleness.ts`

The single staleness rule of overviews: the baseline of a page and the reasons between two baselines. Pure, no I/O.

## Directory

- [`packages/memory-store/ts/repo_map/pages/`](../pages.md)

## Imports

- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](overviews.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/pages/page.ts`](page.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pageBaseline`](#interface-pageBaseline) | function | ×1 | ×1 | The baseline of a page: its own files with their headers, its children with their latest overview texts. | `packages/memory-store/ts/repo_map/pages/staleness.ts:31-35` |
| [`staleReasons`](#interface-staleReasons) | function | ×1 | ×1 | Why an overview written against `stored` is stale for a page whose baseline is `current`; empty = current. | `packages/memory-store/ts/repo_map/pages/staleness.ts:60-66` |

<a id="interface-pageBaseline"></a>

**`pageBaseline`** · `packages/memory-store/ts/repo_map/pages/staleness.ts:31-35` · function · ×1 files · ×1 uses

```ts
export function pageBaseline(files: readonly PageFile[], childOverviewTexts: ReadonlyMap<DirectoryPath, string | null>): Baseline
```

The baseline of a page: its own files with their headers, its children with their latest overview texts.

<a id="interface-staleReasons"></a>

**`staleReasons`** · `packages/memory-store/ts/repo_map/pages/staleness.ts:60-66` · function · ×1 files · ×1 uses

```ts
export function staleReasons(stored: Baseline, current: Baseline): StaleReason[]
```

Why an overview written against `stored` is stale for a page whose baseline is `current`; empty = current.
