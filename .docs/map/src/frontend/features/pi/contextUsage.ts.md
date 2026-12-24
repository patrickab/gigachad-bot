# `src/frontend/features/pi/contextUsage.ts`

Computes what fills an agent thread's context window: labelled parts, their details and the shares of the usage bar

The top bar's context popover explains where a thread's tokens go: system prompt, context files, tools and conversation. This file turns the backend's harness-neutral breakdown into those rows and into the bar with free space and compaction buffer.

Consumes:
- The backend's context breakdown, whose optional fields (per-tool rows, skills, conversation split, compaction reserve) yield rows only when present

Provides:
- The parts in display order, empty ones included; the view drops them
- The bar's segments and the point where auto-compaction starts
- Short token count formatting, also used outside the popover, and share formatting for the popover

Invariants:
- A part made of several counts is estimated when any of them is
- With a known window the parts are scaled to the used tokens; without one the bar shows the parts alone

Facts:
- The conversation split is counted separately and need not sum to the conversation total, which is why the bar normalises
- Skill tokens are already inside the system prompt: they are details, never added on top
- Tools are grouped by origin only once an MCP server is listed; the groups then replace the flat list

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/ContextUsagePopover.tsx`](ContextUsagePopover.tsx.md)
- [`src/frontend/features/pi/FactoryDocs.tsx`](FactoryDocs.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/useThreadContextBreakdown.ts`](useThreadContextBreakdown.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContextBreakdown`](../../lib/domain/threads.ts.md#interface-ContextBreakdown) | re-export | ×4 | ×8 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/pi/contextUsage.ts:16` |
| [`formatCount`](#interface-formatCount) | function | ×3 | ×13 | `950`, `11.5k`, `388k`, `1.05M`: three significant digits at most. | `src/frontend/features/pi/contextUsage.ts:128-133` |
| [`ContextBarSegment`](#interface-ContextBarSegment) | interface | ×1 | ×1 | A bar segment: a part, the free space, or the compaction buffer. `share` is of the whole bar, 0..1. | `src/frontend/features/pi/contextUsage.ts:95` |
| [`ContextDetail`](#interface-ContextDetail) | interface | ×1 | ×1 | One row under a part: a skill, a context file, a tool. | `src/frontend/features/pi/contextUsage.ts:25` |
| [`ContextPart`](#interface-ContextPart) | interface | ×1 | ×5 |  | `src/frontend/features/pi/contextUsage.ts:30-40` |
| [`ContextPartId`](#interface-ContextPartId) | type | ×1 | ×3 |  | `src/frontend/features/pi/contextUsage.ts:18-20` |
| [`contextBar`](#interface-contextBar) | function | ×1 | ×2 | The window as shares: every non-empty part by its tokens, then free space and the compaction buffer once the window is… | `src/frontend/features/pi/contextUsage.ts:106-125` |
| [`contextParts`](#interface-contextParts) | function | ×1 | ×1 | The breakdown's parts in the popover's order: prompt parts, then the conversation's. Empty parts are kept, the view… | `src/frontend/features/pi/contextUsage.ts:84-92` |
| [`formatShare`](#interface-formatShare) | function | ×1 | ×4 | `37%`, `&lt;1%` for a non-zero share under one percent, `0%`. | `src/frontend/features/pi/contextUsage.ts:136-140` |
| [`ContextBar`](#interface-ContextBar) | interface | ×0 | ×0 |  | `src/frontend/features/pi/contextUsage.ts:97-103` |
| [`ToolGroup`](#interface-ToolGroup) | interface | ×0 | ×0 | The tools of one origin: the harness's built-in tools (`server` null) or one MCP server's. | `src/frontend/features/pi/contextUsage.ts:28` |

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/frontend/features/pi/contextUsage.ts:16` · re-export · ×4 files · ×8 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ContextBreakdown)

<a id="interface-formatCount"></a>

**`formatCount`** · `src/frontend/features/pi/contextUsage.ts:128-133` · function · ×3 files · ×13 uses

```ts
export function formatCount(value: number): string
```

`950`, `11.5k`, `388k`, `1.05M`: three significant digits at most.

<a id="interface-ContextBarSegment"></a>

**`ContextBarSegment`** · `src/frontend/features/pi/contextUsage.ts:95` · interface · ×1 files · ×1 uses

```ts
export interface ContextBarSegment
```

A bar segment: a part, the free space, or the compaction buffer. `share` is of the whole bar, 0..1.

<a id="interface-ContextDetail"></a>

**`ContextDetail`** · `src/frontend/features/pi/contextUsage.ts:25` · interface · ×1 files · ×1 uses

```ts
export interface ContextDetail
```

One row under a part: a skill, a context file, a tool.

<a id="interface-ContextPart"></a>

**`ContextPart`** · `src/frontend/features/pi/contextUsage.ts:30-40` · interface · ×1 files · ×5 uses

```ts
export interface ContextPart
```

<a id="interface-ContextPartId"></a>

**`ContextPartId`** · `src/frontend/features/pi/contextUsage.ts:18-20` · type · ×1 files · ×3 uses

```ts
export type ContextPartId
```

<a id="interface-contextBar"></a>

**`contextBar`** · `src/frontend/features/pi/contextUsage.ts:106-125` · function · ×1 files · ×2 uses

```ts
export function contextBar(breakdown: ContextBreakdown): ContextBar
```

The window as shares: every non-empty part by its tokens, then free space and the compaction buffer once the window is known.

<a id="interface-contextParts"></a>

**`contextParts`** · `src/frontend/features/pi/contextUsage.ts:84-92` · function · ×1 files · ×1 uses

```ts
export function contextParts(breakdown: ContextBreakdown): ContextPart[]
```

The breakdown's parts in the popover's order: prompt parts, then the conversation's. Empty parts are kept, the view drops them.

<a id="interface-formatShare"></a>

**`formatShare`** · `src/frontend/features/pi/contextUsage.ts:136-140` · function · ×1 files · ×4 uses

```ts
export function formatShare(part: number, whole: number): string
```

`37%`, `<1%` for a non-zero share under one percent, `0%`.

<a id="interface-ContextBar"></a>

**`ContextBar`** · `src/frontend/features/pi/contextUsage.ts:97-103` · interface · ×0 files · ×0 uses

```ts
export interface ContextBar
```

<a id="interface-ToolGroup"></a>

**`ToolGroup`** · `src/frontend/features/pi/contextUsage.ts:28` · interface · ×0 files · ×0 uses

```ts
export interface ToolGroup
```

The tools of one origin: the harness's built-in tools (`server` null) or one MCP server's.
