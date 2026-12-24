# `packages/memory-store/ts/exploration/report.ts`

The report of an exploration: its confirmed findings as Markdown by rank and area, its rejected ones as one line each.…

## Directory

- [`packages/memory-store/ts/exploration/`](../exploration.md)

## Imports

- [`packages/memory-store/ts/exploration/records.ts`](records.ts.md)

## Imported by

- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reportMarkdown`](#interface-reportMarkdown) | function | ×1 | ×1 | The report of `exploration` over `findings`, given in the order they were added. | `packages/memory-store/ts/exploration/report.ts:122-131` |

<a id="interface-reportMarkdown"></a>

**`reportMarkdown`** · `packages/memory-store/ts/exploration/report.ts:122-131` · function · ×1 files · ×1 uses

```ts
export function reportMarkdown(exploration: Exploration, findings: readonly Finding[]): string
```

The report of `exploration` over `findings`, given in the order they were added.
