# `src/frontend/features/pi/contextUsage.ts`

What a Pi session's context is made of, from the user's Pi extension `context-usage`…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imported by

- [`src/frontend/features/pi/ContextUsagePopover.tsx`](ContextUsagePopover.tsx.md)
- [`src/frontend/features/pi/FactoryDocs.tsx`](FactoryDocs.tsx.md)
- [`src/frontend/features/pi/FoldedContext.tsx`](FoldedContext.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`formatCount`](#interface-formatCount) | function | ×4 | ×19 | `950`, `11.5k`, `388k`, `1.05M`: three significant digits at most. | `src/frontend/features/pi/contextUsage.ts:137-142` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | interface | ×2 | ×5 |  | `src/frontend/features/pi/contextUsage.ts:38-48` |
| [`CONTEXT_USAGE_WIDGET_KEY`](#interface-CONTEXT_USAGE_WIDGET_KEY) | constant | ×1 | ×1 |  | `src/frontend/features/pi/contextUsage.ts:13` |
| [`ContextBarSegment`](#interface-ContextBarSegment) | interface | ×1 | ×1 | A bar segment: a category, the free space, or the compaction buffer. `share` is of the whole bar, 0..1. | `src/frontend/features/pi/contextUsage.ts:101` |
| [`ContextCategory`](#interface-ContextCategory) | interface | ×1 | ×7 |  | `src/frontend/features/pi/contextUsage.ts:25-36` |
| [`ContextCategoryId`](#interface-ContextCategoryId) | type | ×1 | ×3 |  | `src/frontend/features/pi/contextUsage.ts:15-17` |
| [`ContextItem`](#interface-ContextItem) | interface | ×1 | ×1 | `text` is the part as the model gets it, for inspection; absent from an older extension. | `src/frontend/features/pi/contextUsage.ts:20` |
| [`contextBar`](#interface-contextBar) | function | ×1 | ×2 | The window as shares: every non-empty category, then free space and the compaction buffer once Pi measured the tokens. | `src/frontend/features/pi/contextUsage.ts:112-134` |
| [`formatShare`](#interface-formatShare) | function | ×1 | ×3 | `37%`, `&lt;1%` for a non-zero share under one percent, `0%`. | `src/frontend/features/pi/contextUsage.ts:145-149` |
| [`parseContextUsage`](#interface-parseContextUsage) | function | ×1 | ×1 | The breakdown a `context_usage` widget carries; null without lines, for another version or a malformed line. | `src/frontend/features/pi/contextUsage.ts:75-98` |
| [`ContextBar`](#interface-ContextBar) | interface | ×0 | ×0 |  | `src/frontend/features/pi/contextUsage.ts:103-109` |

<a id="interface-formatCount"></a>

**`formatCount`** · `src/frontend/features/pi/contextUsage.ts:137-142` · function · ×4 files · ×19 uses

```ts
export function formatCount(value: number): string
```

`950`, `11.5k`, `388k`, `1.05M`: three significant digits at most.

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/frontend/features/pi/contextUsage.ts:38-48` · interface · ×2 files · ×5 uses

```ts
export interface ContextBreakdown
```

<a id="interface-CONTEXT_USAGE_WIDGET_KEY"></a>

**`CONTEXT_USAGE_WIDGET_KEY`** · `src/frontend/features/pi/contextUsage.ts:13` · constant · ×1 files · ×1 uses

```ts
export const CONTEXT_USAGE_WIDGET_KEY
```

<a id="interface-ContextBarSegment"></a>

**`ContextBarSegment`** · `src/frontend/features/pi/contextUsage.ts:101` · interface · ×1 files · ×1 uses

```ts
export interface ContextBarSegment
```

A bar segment: a category, the free space, or the compaction buffer. `share` is of the whole bar, 0..1.

<a id="interface-ContextCategory"></a>

**`ContextCategory`** · `src/frontend/features/pi/contextUsage.ts:25-36` · interface · ×1 files · ×7 uses

```ts
export interface ContextCategory
```

<a id="interface-ContextCategoryId"></a>

**`ContextCategoryId`** · `src/frontend/features/pi/contextUsage.ts:15-17` · type · ×1 files · ×3 uses

```ts
export type ContextCategoryId
```

<a id="interface-ContextItem"></a>

**`ContextItem`** · `src/frontend/features/pi/contextUsage.ts:20` · interface · ×1 files · ×1 uses

```ts
export interface ContextItem
```

`text` is the part as the model gets it, for inspection; absent from an older extension.

<a id="interface-contextBar"></a>

**`contextBar`** · `src/frontend/features/pi/contextUsage.ts:112-134` · function · ×1 files · ×2 uses

```ts
export function contextBar(breakdown: ContextBreakdown): ContextBar
```

The window as shares: every non-empty category, then free space and the compaction buffer once Pi measured the tokens.

<a id="interface-formatShare"></a>

**`formatShare`** · `src/frontend/features/pi/contextUsage.ts:145-149` · function · ×1 files · ×3 uses

```ts
export function formatShare(part: number, whole: number): string
```

`37%`, `<1%` for a non-zero share under one percent, `0%`.

<a id="interface-parseContextUsage"></a>

**`parseContextUsage`** · `src/frontend/features/pi/contextUsage.ts:75-98` · function · ×1 files · ×1 uses

```ts
export function parseContextUsage(lines: readonly string[] | undefined): ContextBreakdown | null
```

The breakdown a `context_usage` widget carries; null without lines, for another version or a malformed line.

<a id="interface-ContextBar"></a>

**`ContextBar`** · `src/frontend/features/pi/contextUsage.ts:103-109` · interface · ×0 files · ×0 uses

```ts
export interface ContextBar
```
