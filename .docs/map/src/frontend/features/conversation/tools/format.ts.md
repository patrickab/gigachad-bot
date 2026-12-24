# `src/frontend/features/conversation/tools/format.ts`

Turns a tool call's name and arguments into the category, preview, command and duration texts its row shows.

Consumes:
- Tool naming conventions of Pi and omp (the agent engines) and their argument names: command, path, file_path, pattern, query

Provides:
- A category per tool that decides its icon, whether its row starts open and whether its path can be clicked
- A readable summary of a todo tool call
- The web address behind a read of an http(s) URL, without read selectors such as :raw or :10-20

Invariants:
- Arguments are untrusted model output that is still incomplete while streaming: every reader checks types and falls back to an empty text or null

Facts:
- The category checks run in order: web_search counts as search, not web, because any name containing "search" matches first
- Row previews are cut at 120 characters, and without a known argument name the first argument is shown
- ls belongs to the read category but gets no file path, so its preview is not a link

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/factory/ReviewStep.tsx`](../../factory/ReviewStep.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../../factory/TaskTimeline.tsx.md)
- [`src/frontend/features/factory/WaveOutcome.tsx`](../../factory/WaveOutcome.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](../../pi/FactoryTool.tsx.md)
- [`src/frontend/features/threads/ThreadActivityLine.tsx`](../../threads/ThreadActivityLine.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`formatDuration`](#interface-formatDuration) | function | ×6 | ×6 | Seconds label for a run duration (`0.4s`, `12s`). | `src/frontend/features/conversation/tools/format.ts:123-126` |
| [`getToolPreview`](#interface-getToolPreview) | function | ×2 | ×2 | Short row preview: the command, path, pattern or query the call acts on. | `src/frontend/features/conversation/tools/format.ts:72-81` |
| [`ToolCategory`](#interface-ToolCategory) | type | ×1 | ×1 |  | `src/frontend/features/conversation/tools/format.ts:5` |
| [`formatToolCommand`](#interface-formatToolCommand) | function | ×1 | ×1 | The `$ …` line of the expanded row. | `src/frontend/features/conversation/tools/format.ts:84-93` |
| [`getTodoSummary`](#interface-getTodoSummary) | function | ×1 | ×1 | Human summary of a todo tool call (`op` plus task), null when the arguments carry no `op`. | `src/frontend/features/conversation/tools/format.ts:26-52` |
| [`getToolCategory`](#interface-getToolCategory) | function | ×1 | ×2 | Icon and wording group of a tool, from Pi's built-in names and omp's conventions. | `src/frontend/features/conversation/tools/format.ts:12-23` |
| [`getToolFilePath`](#interface-getToolFilePath) | function | ×1 | ×1 | Path a read/edit/write call targets, null for other tools or a missing path. | `src/frontend/features/conversation/tools/format.ts:96-103` |
| [`hasUrlScheme`](#interface-hasUrlScheme) | function | ×1 | ×1 | Whether a path carries a URL scheme (`https://`, `local://`, ...) rather than naming a file. | `src/frontend/features/conversation/tools/format.ts:106-108` |
| [`readTargetWebUrl`](#interface-readTargetWebUrl) | function | ×1 | ×1 | The page a `read` of an http(s) URL fetched, without read selectors such as `:raw` or `:10-20`. | `src/frontend/features/conversation/tools/format.ts:111-120` |
| [`safeJson`](#interface-safeJson) | function | ×1 | ×3 | JSON text of a value, empty when it cannot be serialized. | `src/frontend/features/conversation/tools/format.ts:63-69` |
| [`TodoSummary`](#interface-TodoSummary) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/tools/format.ts:7` |

<a id="interface-formatDuration"></a>

**`formatDuration`** · `src/frontend/features/conversation/tools/format.ts:123-126` · function · ×6 files · ×6 uses

```ts
export function formatDuration(durationMs: number): string
```

Seconds label for a run duration (`0.4s`, `12s`).

<a id="interface-getToolPreview"></a>

**`getToolPreview`** · `src/frontend/features/conversation/tools/format.ts:72-81` · function · ×2 files · ×2 uses

```ts
export function getToolPreview(call: ToolCall): string
```

Short row preview: the command, path, pattern or query the call acts on.

<a id="interface-ToolCategory"></a>

**`ToolCategory`** · `src/frontend/features/conversation/tools/format.ts:5` · type · ×1 files · ×1 uses

```ts
export type ToolCategory
```

<a id="interface-formatToolCommand"></a>

**`formatToolCommand`** · `src/frontend/features/conversation/tools/format.ts:84-93` · function · ×1 files · ×1 uses

```ts
export function formatToolCommand(call: ToolCall): string
```

The `$ …` line of the expanded row.

<a id="interface-getTodoSummary"></a>

**`getTodoSummary`** · `src/frontend/features/conversation/tools/format.ts:26-52` · function · ×1 files · ×1 uses

```ts
export function getTodoSummary(input: unknown): TodoSummary | null
```

Human summary of a todo tool call (`op` plus task), null when the arguments carry no `op`.

<a id="interface-getToolCategory"></a>

**`getToolCategory`** · `src/frontend/features/conversation/tools/format.ts:12-23` · function · ×1 files · ×2 uses

```ts
export function getToolCategory(toolName: string): ToolCategory
```

Icon and wording group of a tool, from Pi's built-in names and omp's conventions.

<a id="interface-getToolFilePath"></a>

**`getToolFilePath`** · `src/frontend/features/conversation/tools/format.ts:96-103` · function · ×1 files · ×1 uses

```ts
export function getToolFilePath(call: ToolCall): string | null
```

Path a read/edit/write call targets, null for other tools or a missing path.

<a id="interface-hasUrlScheme"></a>

**`hasUrlScheme`** · `src/frontend/features/conversation/tools/format.ts:106-108` · function · ×1 files · ×1 uses

```ts
export function hasUrlScheme(path: string): boolean
```

Whether a path carries a URL scheme (`https://`, `local://`, ...) rather than naming a file.

<a id="interface-readTargetWebUrl"></a>

**`readTargetWebUrl`** · `src/frontend/features/conversation/tools/format.ts:111-120` · function · ×1 files · ×1 uses

```ts
export function readTargetWebUrl(target: string): string | null
```

The page a `read` of an http(s) URL fetched, without read selectors such as `:raw` or `:10-20`.

<a id="interface-safeJson"></a>

**`safeJson`** · `src/frontend/features/conversation/tools/format.ts:63-69` · function · ×1 files · ×3 uses

```ts
export function safeJson(value: unknown): string
```

JSON text of a value, empty when it cannot be serialized.

<a id="interface-TodoSummary"></a>

**`TodoSummary`** · `src/frontend/features/conversation/tools/format.ts:7` · interface · ×0 files · ×0 uses

```ts
export interface TodoSummary
```
