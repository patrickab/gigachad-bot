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
- [`src/frontend/features/factory/ReviewStep.tsx`](../../factory/ReviewStep.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../../factory/TaskTimeline.tsx.md)
- [`src/frontend/features/factory/WaveOutcome.tsx`](../../factory/WaveOutcome.tsx.md)
- [`src/frontend/features/pi/subagents.ts`](../../pi/subagents.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`formatDuration`](#interface-formatDuration) | function | ×5 | ×6 | Label for a run duration (`0.4s`, `12s`, `20m 5s`, `1h 5m`). | `src/frontend/features/conversation/tools/format.ts:168-175` |
| [`ToolCategory`](#interface-ToolCategory) | type | ×1 | ×1 |  | `src/frontend/features/conversation/tools/format.ts:5` |
| [`formatTokenEstimate`](#interface-formatTokenEstimate) | function | ×1 | ×1 | Rough size of a text in the model's context (`~850`, `~1.2k`), empty for no text. Harnesses report no count per call. | `src/frontend/features/conversation/tools/format.ts:180-185` |
| [`formatToolCommand`](#interface-formatToolCommand) | function | ×1 | ×1 | The `$ …` line of the expanded row. | `src/frontend/features/conversation/tools/format.ts:128-138` |
| [`getTodoSummary`](#interface-getTodoSummary) | function | ×1 | ×1 | Human summary of a todo tool call (`op` plus task), null when the arguments carry no `op`. | `src/frontend/features/conversation/tools/format.ts:61-87` |
| [`getToolCategory`](#interface-getToolCategory) | function | ×1 | ×1 | Icon and wording group of a tool, from Pi's built-in names and omp's conventions. | `src/frontend/features/conversation/tools/format.ts:47-58` |
| [`getToolFilePath`](#interface-getToolFilePath) | function | ×1 | ×2 | Path a read/edit/write call targets, null for other tools or a missing path. | `src/frontend/features/conversation/tools/format.ts:141-148` |
| [`getToolLabel`](#interface-getToolLabel) | function | ×1 | ×1 | The name a row shows: `Shell` for `bash`, `Web search` for `mcp__gigachad__web_search`. | `src/frontend/features/conversation/tools/format.ts:21-25` |
| [`getToolPreview`](#interface-getToolPreview) | function | ×1 | ×1 | Short row preview: a shell call's description, else the command, path, pattern or query the call acts on. | `src/frontend/features/conversation/tools/format.ts:114-125` |
| [`getWrittenText`](#interface-getWrittenText) | function | ×1 | ×1 | The text a `write` call puts into its file, as far as it is written; null for every other call. | `src/frontend/features/conversation/tools/format.ts:35-38` |
| [`hasUrlScheme`](#interface-hasUrlScheme) | function | ×1 | ×1 | Whether a path carries a URL scheme (`https://`, `local://`, ...) rather than naming a file. | `src/frontend/features/conversation/tools/format.ts:151-153` |
| [`languageOfPath`](#interface-languageOfPath) | function | ×1 | ×2 | The highlighter's language for a file: its extension, or its name without one (`Dockerfile`). | `src/frontend/features/conversation/tools/format.ts:41-44` |
| [`readTargetWebUrl`](#interface-readTargetWebUrl) | function | ×1 | ×1 | The page a `read` of an http(s) URL fetched, without read selectors such as `:raw` or `:10-20`. | `src/frontend/features/conversation/tools/format.ts:156-165` |
| [`safeJson`](#interface-safeJson) | function | ×1 | ×3 | JSON text of a value, empty when it cannot be serialized. | `src/frontend/features/conversation/tools/format.ts:99-105` |
| [`shellOutcome`](#interface-shellOutcome) | function | ×1 | ×1 | How a failed shell command ended, from the status line Pi puts last in its output; null when it says nothing. | `src/frontend/features/conversation/tools/format.ts:28-32` |
| [`TodoSummary`](#interface-TodoSummary) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/tools/format.ts:7` |
| [`toolBaseName`](#interface-toolBaseName) | function | ×0 | ×0 | The tool's own name: an MCP tool's (`mcp__&lt;server>__&lt;tool>`) without its server. | `src/frontend/features/conversation/tools/format.ts:12-14` |

<a id="interface-formatDuration"></a>

**`formatDuration`** · `src/frontend/features/conversation/tools/format.ts:168-175` · function · ×5 files · ×6 uses

```ts
export function formatDuration(durationMs: number): string
```

Label for a run duration (`0.4s`, `12s`, `20m 5s`, `1h 5m`).

<a id="interface-ToolCategory"></a>

**`ToolCategory`** · `src/frontend/features/conversation/tools/format.ts:5` · type · ×1 files · ×1 uses

```ts
export type ToolCategory
```

<a id="interface-formatTokenEstimate"></a>

**`formatTokenEstimate`** · `src/frontend/features/conversation/tools/format.ts:180-185` · function · ×1 files · ×1 uses

```ts
export function formatTokenEstimate(text: string): string
```

Rough size of a text in the model's context (`~850`, `~1.2k`), empty for no text. Harnesses report no count per call.

<a id="interface-formatToolCommand"></a>

**`formatToolCommand`** · `src/frontend/features/conversation/tools/format.ts:128-138` · function · ×1 files · ×1 uses

```ts
export function formatToolCommand(call: ToolCall): string
```

The `$ …` line of the expanded row.

<a id="interface-getTodoSummary"></a>

**`getTodoSummary`** · `src/frontend/features/conversation/tools/format.ts:61-87` · function · ×1 files · ×1 uses

```ts
export function getTodoSummary(input: unknown): TodoSummary | null
```

Human summary of a todo tool call (`op` plus task), null when the arguments carry no `op`.

<a id="interface-getToolCategory"></a>

**`getToolCategory`** · `src/frontend/features/conversation/tools/format.ts:47-58` · function · ×1 files · ×1 uses

```ts
export function getToolCategory(toolName: string): ToolCategory
```

Icon and wording group of a tool, from Pi's built-in names and omp's conventions.

<a id="interface-getToolFilePath"></a>

**`getToolFilePath`** · `src/frontend/features/conversation/tools/format.ts:141-148` · function · ×1 files · ×2 uses

```ts
export function getToolFilePath(call: ToolCall): string | null
```

Path a read/edit/write call targets, null for other tools or a missing path.

<a id="interface-getToolLabel"></a>

**`getToolLabel`** · `src/frontend/features/conversation/tools/format.ts:21-25` · function · ×1 files · ×1 uses

```ts
export function getToolLabel(toolName: string): string
```

The name a row shows: `Shell` for `bash`, `Web search` for `mcp__gigachad__web_search`.

<a id="interface-getToolPreview"></a>

**`getToolPreview`** · `src/frontend/features/conversation/tools/format.ts:114-125` · function · ×1 files · ×1 uses

```ts
export function getToolPreview(call: ToolCall): string
```

Short row preview: a shell call's description, else the command, path, pattern or query the call acts on.

<a id="interface-getWrittenText"></a>

**`getWrittenText`** · `src/frontend/features/conversation/tools/format.ts:35-38` · function · ×1 files · ×1 uses

```ts
export function getWrittenText(call: ToolCall): string | null
```

The text a `write` call puts into its file, as far as it is written; null for every other call.

<a id="interface-hasUrlScheme"></a>

**`hasUrlScheme`** · `src/frontend/features/conversation/tools/format.ts:151-153` · function · ×1 files · ×1 uses

```ts
export function hasUrlScheme(path: string): boolean
```

Whether a path carries a URL scheme (`https://`, `local://`, ...) rather than naming a file.

<a id="interface-languageOfPath"></a>

**`languageOfPath`** · `src/frontend/features/conversation/tools/format.ts:41-44` · function · ×1 files · ×2 uses

```ts
export function languageOfPath(path: string | null | undefined): string
```

The highlighter's language for a file: its extension, or its name without one (`Dockerfile`).

<a id="interface-readTargetWebUrl"></a>

**`readTargetWebUrl`** · `src/frontend/features/conversation/tools/format.ts:156-165` · function · ×1 files · ×1 uses

```ts
export function readTargetWebUrl(target: string): string | null
```

The page a `read` of an http(s) URL fetched, without read selectors such as `:raw` or `:10-20`.

<a id="interface-safeJson"></a>

**`safeJson`** · `src/frontend/features/conversation/tools/format.ts:99-105` · function · ×1 files · ×3 uses

```ts
export function safeJson(value: unknown): string
```

JSON text of a value, empty when it cannot be serialized.

<a id="interface-shellOutcome"></a>

**`shellOutcome`** · `src/frontend/features/conversation/tools/format.ts:28-32` · function · ×1 files · ×1 uses

```ts
export function shellOutcome(output: string): string | null
```

How a failed shell command ended, from the status line Pi puts last in its output; null when it says nothing.

<a id="interface-TodoSummary"></a>

**`TodoSummary`** · `src/frontend/features/conversation/tools/format.ts:7` · interface · ×0 files · ×0 uses

```ts
export interface TodoSummary
```

<a id="interface-toolBaseName"></a>

**`toolBaseName`** · `src/frontend/features/conversation/tools/format.ts:12-14` · function · ×0 files · ×0 uses

```ts
export function toolBaseName(name: string): string
```

The tool's own name: an MCP tool's (`mcp__<server>__<tool>`) without its server.
