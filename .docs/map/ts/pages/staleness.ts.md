# `ts/pages/staleness.ts`

The single rule deciding why a directory overview is stale, by comparing digests of headers and child overviews.

Pure, no I/O.

Consumes:
- Baseline (ts/pages/overviews.ts)
- PageFile, StaleReason (ts/types.ts)

Provides:
- pageBaseline(files, childOverviewTexts)
- staleReasons(stored, current), sorted by path then kind

Invariants:
- Staleness is by content only; no commit is stored or compared
- Reasons: file_added, file_removed, header_changed, child_added, child_removed, child_overview_replaced

## Directory

- [`ts/pages/`](../pages.md)

## Imports

- [`ts/pages/overviews.ts`](overviews.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/pages/page.ts`](page.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pageBaseline`](#interface-pageBaseline) | function | ×1 | ×1 | The baseline of a page: its own files with their headers, its children with their latest overview texts. | `ts/pages/staleness.ts:31-35` |
| [`staleReasons`](#interface-staleReasons) | function | ×1 | ×1 | Why an overview written against `stored` is stale for a page whose baseline is `current`; empty = current. | `ts/pages/staleness.ts:60-66` |

<a id="interface-pageBaseline"></a>

**`pageBaseline`** · `ts/pages/staleness.ts:31-35` · function · ×1 files · ×1 uses

```ts
export function pageBaseline(files: readonly PageFile[], childOverviewTexts: ReadonlyMap<DirectoryPath, string | null>): Baseline
```

The baseline of a page: its own files with their headers, its children with their latest overview texts.

<a id="interface-staleReasons"></a>

**`staleReasons`** · `ts/pages/staleness.ts:60-66` · function · ×1 files · ×1 uses

```ts
export function staleReasons(stored: Baseline, current: Baseline): StaleReason[]
```

Why an overview written against `stored` is stale for a page whose baseline is `current`; empty = current.
