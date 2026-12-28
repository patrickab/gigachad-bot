# `src/frontend/features/conversation/tools/format.ts`

Turns a tool call's name, arguments and run time into the category, preview, command and duration texts its row shows.

Consumes:
- Tool naming conventions of Pi and omp (the agent engines) and their argument names: command, path, file_path, pattern, query

Provides:
- A category per tool that decides its icon, whether its row starts open and whether its path can be clicked
- A readable summary of a todo tool call
- The web address behind a read of an http(s) URL, without read selectors such as :raw or :10-20

Invariants:
- Arguments are untrusted model output that is still incomplete while streaming: every reader checks types and falls back to an empty text, null or, for the command line, the tool's name

Facts:
- The category checks run in order: web_search counts as search, not web, because any name containing "search" matches first
- Row previews are cut at 120 characters, except a todo call's summary, and without a known argument name the first argument is shown
- ls belongs to the read category but gets no file path, so its preview is not a link

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/DiffView.tsx`](DiffView.tsx.md)
- [`src/frontend/features/conversation/tools/RowFigures.tsx`](RowFigures.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/ToolRowFrame.tsx`](ToolRowFrame.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolCategory`](#interface-ToolCategory) | type | ×2 | ×2 |  | `src/frontend/features/conversation/tools/format.ts:6` |
| [`formatDuration`](#interface-formatDuration) | function | ×1 | ×2 | `0.4s`, `12s`, `20m 5s`, `1h 5m`. | `src/frontend/features/conversation/tools/format.ts:163-170` |
| [`formatTokenEstimate`](#interface-formatTokenEstimate) | function | ×1 | ×1 | Rough size of `chars` characters in the model's context (`~850`, `~1.2k`), empty for none. | `src/frontend/features/conversation/tools/format.ts:176-181` |
| [`formatToolCommand`](#interface-formatToolCommand) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/format.ts:125-135` |
| [`getTodoSummary`](#interface-getTodoSummary) | function | ×1 | ×1 | Null when the arguments carry no `op`. | `src/frontend/features/conversation/tools/format.ts:61-87` |
| [`getToolCategory`](#interface-getToolCategory) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/format.ts:47-58` |
| [`getToolFilePath`](#interface-getToolFilePath) | function | ×1 | ×2 |  | `src/frontend/features/conversation/tools/format.ts:137-144` |
| [`getToolLabel`](#interface-getToolLabel) | function | ×1 | ×1 | `Shell` for `bash`, `Web search` for `mcp__gigachad__web_search`. | `src/frontend/features/conversation/tools/format.ts:22-26` |
| [`getToolPreview`](#interface-getToolPreview) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/format.ts:112-123` |
| [`getWrittenText`](#interface-getWrittenText) | function | ×1 | ×1 | The text of a `write` call as far as it is written; null for every other call. | `src/frontend/features/conversation/tools/format.ts:36-39` |
| [`hasUrlScheme`](#interface-hasUrlScheme) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/format.ts:146-148` |
| [`languageOfPath`](#interface-languageOfPath) | function | ×1 | ×2 | The extension, or the whole name without one (`Dockerfile`). | `src/frontend/features/conversation/tools/format.ts:42-45` |
| [`readTargetWebUrl`](#interface-readTargetWebUrl) | function | ×1 | ×1 | The page a `read` of an http(s) URL fetched, without read selectors such as `:raw` or `:10-20`. | `src/frontend/features/conversation/tools/format.ts:151-160` |
| [`safeJson`](#interface-safeJson) | function | ×1 | ×3 | JSON text of a value, empty when it cannot be serialized. | `src/frontend/features/conversation/tools/format.ts:98-104` |
| [`shellOutcome`](#interface-shellOutcome) | function | ×1 | ×1 | How a failed shell command ended, from the status line Pi puts last in its output; null when it says nothing. | `src/frontend/features/conversation/tools/format.ts:29-33` |
| [`toolBaseName`](#interface-toolBaseName) | function | ×1 | ×1 | The tool's own name: an MCP tool's (`mcp__&lt;server>__&lt;tool>`) without its server. | `src/frontend/features/conversation/tools/format.ts:13-15` |
| [`TodoSummary`](#interface-TodoSummary) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/tools/format.ts:8` |

<a id="interface-ToolCategory"></a>

**`ToolCategory`** · `src/frontend/features/conversation/tools/format.ts:6` · type · ×2 files · ×2 uses

```ts
export type ToolCategory
```

<a id="interface-formatDuration"></a>

**`formatDuration`** · `src/frontend/features/conversation/tools/format.ts:163-170` · function · ×1 files · ×2 uses

```ts
export function formatDuration(durationMs: number): string
```

`0.4s`, `12s`, `20m 5s`, `1h 5m`.

<a id="interface-formatTokenEstimate"></a>

**`formatTokenEstimate`** · `src/frontend/features/conversation/tools/format.ts:176-181` · function · ×1 files · ×1 uses

```ts
export function formatTokenEstimate(chars: number): string
```

Rough size of `chars` characters in the model's context (`~850`, `~1.2k`), empty for none.

<a id="interface-formatToolCommand"></a>

**`formatToolCommand`** · `src/frontend/features/conversation/tools/format.ts:125-135` · function · ×1 files · ×1 uses

```ts
export function formatToolCommand(call: ToolCall): string
```

<a id="interface-getTodoSummary"></a>

**`getTodoSummary`** · `src/frontend/features/conversation/tools/format.ts:61-87` · function · ×1 files · ×1 uses

```ts
export function getTodoSummary(input: unknown): TodoSummary | null
```

Null when the arguments carry no `op`.

<a id="interface-getToolCategory"></a>

**`getToolCategory`** · `src/frontend/features/conversation/tools/format.ts:47-58` · function · ×1 files · ×1 uses

```ts
export function getToolCategory(toolName: string): ToolCategory
```

<a id="interface-getToolFilePath"></a>

**`getToolFilePath`** · `src/frontend/features/conversation/tools/format.ts:137-144` · function · ×1 files · ×2 uses

```ts
export function getToolFilePath(call: ToolCall): string | null
```

<a id="interface-getToolLabel"></a>

**`getToolLabel`** · `src/frontend/features/conversation/tools/format.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function getToolLabel(toolName: string): string
```

`Shell` for `bash`, `Web search` for `mcp__gigachad__web_search`.

<a id="interface-getToolPreview"></a>

**`getToolPreview`** · `src/frontend/features/conversation/tools/format.ts:112-123` · function · ×1 files · ×1 uses

```ts
export function getToolPreview(call: ToolCall): string
```

<a id="interface-getWrittenText"></a>

**`getWrittenText`** · `src/frontend/features/conversation/tools/format.ts:36-39` · function · ×1 files · ×1 uses

```ts
export function getWrittenText(call: ToolCall): string | null
```

The text of a `write` call as far as it is written; null for every other call.

<a id="interface-hasUrlScheme"></a>

**`hasUrlScheme`** · `src/frontend/features/conversation/tools/format.ts:146-148` · function · ×1 files · ×1 uses

```ts
export function hasUrlScheme(path: string): boolean
```

<a id="interface-languageOfPath"></a>

**`languageOfPath`** · `src/frontend/features/conversation/tools/format.ts:42-45` · function · ×1 files · ×2 uses

```ts
export function languageOfPath(path: string | null | undefined): string
```

The extension, or the whole name without one (`Dockerfile`).

<a id="interface-readTargetWebUrl"></a>

**`readTargetWebUrl`** · `src/frontend/features/conversation/tools/format.ts:151-160` · function · ×1 files · ×1 uses

```ts
export function readTargetWebUrl(target: string): string | null
```

The page a `read` of an http(s) URL fetched, without read selectors such as `:raw` or `:10-20`.

<a id="interface-safeJson"></a>

**`safeJson`** · `src/frontend/features/conversation/tools/format.ts:98-104` · function · ×1 files · ×3 uses

```ts
export function safeJson(value: unknown): string
```

JSON text of a value, empty when it cannot be serialized.

<a id="interface-shellOutcome"></a>

**`shellOutcome`** · `src/frontend/features/conversation/tools/format.ts:29-33` · function · ×1 files · ×1 uses

```ts
export function shellOutcome(output: string): string | null
```

How a failed shell command ended, from the status line Pi puts last in its output; null when it says nothing.

<a id="interface-toolBaseName"></a>

**`toolBaseName`** · `src/frontend/features/conversation/tools/format.ts:13-15` · function · ×1 files · ×1 uses

```ts
export function toolBaseName(name: string): string
```

The tool's own name: an MCP tool's (`mcp__<server>__<tool>`) without its server.

<a id="interface-TodoSummary"></a>

**`TodoSummary`** · `src/frontend/features/conversation/tools/format.ts:8` · interface · ×0 files · ×0 uses

```ts
export interface TodoSummary
```
