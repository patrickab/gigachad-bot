# `src/frontend/features/pi/contextUsage.ts`

What a Pi session's context is made of, from the user's Pi extension `context-usage`…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/ContextUsagePopover.tsx`](ContextUsagePopover.tsx.md)
- [`src/frontend/features/pi/FactoryDocs.tsx`](FactoryDocs.tsx.md)
- [`src/frontend/features/pi/FoldedContext.tsx`](FoldedContext.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/useThreadContextBreakdown.ts`](useThreadContextBreakdown.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContextBreakdown`](#interface-ContextBreakdown) | interface | ×4 | ×9 |  | `src/frontend/features/pi/contextUsage.ts:44-54` |
| [`formatCount`](#interface-formatCount) | function | ×4 | ×20 | `950`, `11.5k`, `388k`, `1.05M`: three significant digits at most. | `src/frontend/features/pi/contextUsage.ts:195-200` |
| [`ContextBarSegment`](#interface-ContextBarSegment) | interface | ×1 | ×1 | A bar segment: a category, the free space, or the compaction buffer. `share` is of the whole bar, 0..1. | `src/frontend/features/pi/contextUsage.ts:119` |
| [`ContextCategory`](#interface-ContextCategory) | interface | ×1 | ×7 |  | `src/frontend/features/pi/contextUsage.ts:31-42` |
| [`ContextCategoryId`](#interface-ContextCategoryId) | type | ×1 | ×3 |  | `src/frontend/features/pi/contextUsage.ts:21-23` |
| [`ContextItem`](#interface-ContextItem) | interface | ×1 | ×3 | `text` is the part as the model gets it, for inspection; absent from an older extension. | `src/frontend/features/pi/contextUsage.ts:26` |
| [`contextBar`](#interface-contextBar) | function | ×1 | ×2 | The window as shares: every non-empty category, then free space and the compaction buffer once Pi measured the tokens. | `src/frontend/features/pi/contextUsage.ts:130-152` |
| [`formatShare`](#interface-formatShare) | function | ×1 | ×4 | `37%`, `&lt;1%` for a non-zero share under one percent, `0%`. | `src/frontend/features/pi/contextUsage.ts:203-207` |
| [`threadContextBreakdown`](#interface-threadContextBreakdown) | function | ×1 | ×1 | The breakdown of a Pi thread's latest `context_usage` widget item; null without one, or when it was cleared. | `src/frontend/features/pi/contextUsage.ts:111-116` |
| [`toolGroups`](#interface-toolGroups) | function | ×1 | ×1 | The `tools` part's items grouped by origin: built-in first, then MCP servers, largest first. Empty without items. | `src/frontend/features/pi/contextUsage.ts:167-192` |
| [`CONTEXT_USAGE_WIDGET_KEY`](#interface-CONTEXT_USAGE_WIDGET_KEY) | constant | ×0 | ×0 |  | `src/frontend/features/pi/contextUsage.ts:18` |
| [`ContextBar`](#interface-ContextBar) | interface | ×0 | ×0 |  | `src/frontend/features/pi/contextUsage.ts:121-127` |
| [`ToolGroup`](#interface-ToolGroup) | interface | ×0 | ×0 | The tools of one origin: Pi's built-in and extension tools (`server` null), or one MCP server's, items named by tool. | `src/frontend/features/pi/contextUsage.ts:157-164` |
| [`parseContextUsage`](#interface-parseContextUsage) | function | ×0 | ×0 | The breakdown a `context_usage` widget carries; null without lines, for another version or a malformed line. | `src/frontend/features/pi/contextUsage.ts:81-104` |

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/frontend/features/pi/contextUsage.ts:44-54` · interface · ×4 files · ×9 uses

```ts
export interface ContextBreakdown
```

<a id="interface-formatCount"></a>

**`formatCount`** · `src/frontend/features/pi/contextUsage.ts:195-200` · function · ×4 files · ×20 uses

```ts
export function formatCount(value: number): string
```

`950`, `11.5k`, `388k`, `1.05M`: three significant digits at most.

<a id="interface-ContextBarSegment"></a>

**`ContextBarSegment`** · `src/frontend/features/pi/contextUsage.ts:119` · interface · ×1 files · ×1 uses

```ts
export interface ContextBarSegment
```

A bar segment: a category, the free space, or the compaction buffer. `share` is of the whole bar, 0..1.

<a id="interface-ContextCategory"></a>

**`ContextCategory`** · `src/frontend/features/pi/contextUsage.ts:31-42` · interface · ×1 files · ×7 uses

```ts
export interface ContextCategory
```

<a id="interface-ContextCategoryId"></a>

**`ContextCategoryId`** · `src/frontend/features/pi/contextUsage.ts:21-23` · type · ×1 files · ×3 uses

```ts
export type ContextCategoryId
```

<a id="interface-ContextItem"></a>

**`ContextItem`** · `src/frontend/features/pi/contextUsage.ts:26` · interface · ×1 files · ×3 uses

```ts
export interface ContextItem
```

`text` is the part as the model gets it, for inspection; absent from an older extension.

<a id="interface-contextBar"></a>

**`contextBar`** · `src/frontend/features/pi/contextUsage.ts:130-152` · function · ×1 files · ×2 uses

```ts
export function contextBar(breakdown: ContextBreakdown): ContextBar
```

The window as shares: every non-empty category, then free space and the compaction buffer once Pi measured the tokens.

<a id="interface-formatShare"></a>

**`formatShare`** · `src/frontend/features/pi/contextUsage.ts:203-207` · function · ×1 files · ×4 uses

```ts
export function formatShare(part: number, whole: number): string
```

`37%`, `<1%` for a non-zero share under one percent, `0%`.

<a id="interface-threadContextBreakdown"></a>

**`threadContextBreakdown`** · `src/frontend/features/pi/contextUsage.ts:111-116` · function · ×1 files · ×1 uses

```ts
export function threadContextBreakdown(items: readonly ThreadItem[]): ContextBreakdown | null
```

The breakdown of a Pi thread's latest `context_usage` widget item; null without one, or when it was cleared.

<a id="interface-toolGroups"></a>

**`toolGroups`** · `src/frontend/features/pi/contextUsage.ts:167-192` · function · ×1 files · ×1 uses

```ts
export function toolGroups(tools: ContextCategory): ToolGroup[]
```

The `tools` part's items grouped by origin: built-in first, then MCP servers, largest first. Empty without items.

<a id="interface-CONTEXT_USAGE_WIDGET_KEY"></a>

**`CONTEXT_USAGE_WIDGET_KEY`** · `src/frontend/features/pi/contextUsage.ts:18` · constant · ×0 files · ×0 uses

```ts
export const CONTEXT_USAGE_WIDGET_KEY
```

<a id="interface-ContextBar"></a>

**`ContextBar`** · `src/frontend/features/pi/contextUsage.ts:121-127` · interface · ×0 files · ×0 uses

```ts
export interface ContextBar
```

<a id="interface-ToolGroup"></a>

**`ToolGroup`** · `src/frontend/features/pi/contextUsage.ts:157-164` · interface · ×0 files · ×0 uses

```ts
export interface ToolGroup
```

The tools of one origin: Pi's built-in and extension tools (`server` null), or one MCP server's, items named by tool.

<a id="interface-parseContextUsage"></a>

**`parseContextUsage`** · `src/frontend/features/pi/contextUsage.ts:81-104` · function · ×0 files · ×0 uses

```ts
export function parseContextUsage(lines: readonly string[] | undefined): ContextBreakdown | null
```

The breakdown a `context_usage` widget carries; null without lines, for another version or a malformed line.
