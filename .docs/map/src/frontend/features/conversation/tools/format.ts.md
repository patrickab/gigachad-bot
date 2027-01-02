# `src/frontend/features/conversation/tools/format.ts`

Turns a tool call's name, arguments and run time into the category, preview, command and duration texts its row shows.

Consumes:
- Tool naming conventions of Pi and omp (the agent engines) and their argument names, such as command, description, path, file_path, pattern and query

Provides:
- A category per tool that decides its icon, whether its row starts open and whether its path can be clicked
- The web address behind a read of an http(s) URL, without read selectors such as :raw or :10-20

Invariants:
- Arguments are untrusted model output that is still incomplete while streaming: every reader checks types and falls back to an empty text, null or, for the command line, the tool's name

Facts:
- The category checks run in order: web_search counts as search, not web, because any name containing "search" matches first
- A row preview taken from an argument is cut at 120 characters; a shell call's own `description` is shown instead of the command and is not cut
- Without a known argument name the preview shows the first argument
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
- [`src/frontend/features/conversation/tools/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolCategory`](#interface-ToolCategory) | type | ×2 | ×2 |  | `src/frontend/features/conversation/tools/format.ts:6` |
| [`toolBaseName`](#interface-toolBaseName) | function | ×2 | ×2 | The tool's own name: an MCP tool's (`mcp__&lt;server>__&lt;tool>`) without its server. | `src/frontend/features/conversation/tools/format.ts:11-13` |
| [`formatDuration`](#interface-formatDuration) | function | ×1 | ×2 | `0.4s`, `12s`, `20m 5s`, `1h 5m`. | `src/frontend/features/conversation/tools/format.ts:127-134` |
| [`formatTokenEstimate`](#interface-formatTokenEstimate) | function | ×1 | ×1 | Rough size of `chars` characters in the model's context (`~850`, `~1.23k`), empty for none. | `src/frontend/features/conversation/tools/format.ts:140-143` |
| [`formatToolCommand`](#interface-formatToolCommand) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/format.ts:89-99` |
| [`getToolCategory`](#interface-getToolCategory) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/format.ts:45-55` |
| [`getToolFilePath`](#interface-getToolFilePath) | function | ×1 | ×2 |  | `src/frontend/features/conversation/tools/format.ts:101-108` |
| [`getToolLabel`](#interface-getToolLabel) | function | ×1 | ×1 | `Shell` for `bash`, `Web search` for `mcp__gigachad__web_search`. | `src/frontend/features/conversation/tools/format.ts:20-24` |
| [`getToolPreview`](#interface-getToolPreview) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/format.ts:80-87` |
| [`getWrittenText`](#interface-getWrittenText) | function | ×1 | ×1 | The text of a `write` call as far as it is written; null for every other call. | `src/frontend/features/conversation/tools/format.ts:34-37` |
| [`hasUrlScheme`](#interface-hasUrlScheme) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/format.ts:110-112` |
| [`languageOfPath`](#interface-languageOfPath) | function | ×1 | ×2 | The extension, or the whole name without one (`Dockerfile`). | `src/frontend/features/conversation/tools/format.ts:40-43` |
| [`readTargetWebUrl`](#interface-readTargetWebUrl) | function | ×1 | ×1 | The page a `read` of an http(s) URL fetched, without read selectors such as `:raw` or `:10-20`. | `src/frontend/features/conversation/tools/format.ts:115-124` |
| [`safeJson`](#interface-safeJson) | function | ×1 | ×3 | JSON text of a value, empty when it cannot be serialized. | `src/frontend/features/conversation/tools/format.ts:66-72` |
| [`shellOutcome`](#interface-shellOutcome) | function | ×1 | ×1 | How a failed shell command ended, from the status line Pi puts last in its output; null when it says nothing. | `src/frontend/features/conversation/tools/format.ts:27-31` |

<a id="interface-ToolCategory"></a>

**`ToolCategory`** · `src/frontend/features/conversation/tools/format.ts:6` · type · ×2 files · ×2 uses

```ts
export type ToolCategory
```

<a id="interface-toolBaseName"></a>

**`toolBaseName`** · `src/frontend/features/conversation/tools/format.ts:11-13` · function · ×2 files · ×2 uses

```ts
export function toolBaseName(name: string): string
```

The tool's own name: an MCP tool's (`mcp__<server>__<tool>`) without its server.

<a id="interface-formatDuration"></a>

**`formatDuration`** · `src/frontend/features/conversation/tools/format.ts:127-134` · function · ×1 files · ×2 uses

```ts
export function formatDuration(durationMs: number): string
```

`0.4s`, `12s`, `20m 5s`, `1h 5m`.

<a id="interface-formatTokenEstimate"></a>

**`formatTokenEstimate`** · `src/frontend/features/conversation/tools/format.ts:140-143` · function · ×1 files · ×1 uses

```ts
export function formatTokenEstimate(chars: number): string
```

Rough size of `chars` characters in the model's context (`~850`, `~1.23k`), empty for none.

<a id="interface-formatToolCommand"></a>

**`formatToolCommand`** · `src/frontend/features/conversation/tools/format.ts:89-99` · function · ×1 files · ×1 uses

```ts
export function formatToolCommand(call: ToolCall): string
```

<a id="interface-getToolCategory"></a>

**`getToolCategory`** · `src/frontend/features/conversation/tools/format.ts:45-55` · function · ×1 files · ×1 uses

```ts
export function getToolCategory(toolName: string): ToolCategory
```

<a id="interface-getToolFilePath"></a>

**`getToolFilePath`** · `src/frontend/features/conversation/tools/format.ts:101-108` · function · ×1 files · ×2 uses

```ts
export function getToolFilePath(call: ToolCall): string | null
```

<a id="interface-getToolLabel"></a>

**`getToolLabel`** · `src/frontend/features/conversation/tools/format.ts:20-24` · function · ×1 files · ×1 uses

```ts
export function getToolLabel(toolName: string): string
```

`Shell` for `bash`, `Web search` for `mcp__gigachad__web_search`.

<a id="interface-getToolPreview"></a>

**`getToolPreview`** · `src/frontend/features/conversation/tools/format.ts:80-87` · function · ×1 files · ×1 uses

```ts
export function getToolPreview(call: ToolCall): string
```

<a id="interface-getWrittenText"></a>

**`getWrittenText`** · `src/frontend/features/conversation/tools/format.ts:34-37` · function · ×1 files · ×1 uses

```ts
export function getWrittenText(call: ToolCall): string | null
```

The text of a `write` call as far as it is written; null for every other call.

<a id="interface-hasUrlScheme"></a>

**`hasUrlScheme`** · `src/frontend/features/conversation/tools/format.ts:110-112` · function · ×1 files · ×1 uses

```ts
export function hasUrlScheme(path: string): boolean
```

<a id="interface-languageOfPath"></a>

**`languageOfPath`** · `src/frontend/features/conversation/tools/format.ts:40-43` · function · ×1 files · ×2 uses

```ts
export function languageOfPath(path: string | null | undefined): string
```

The extension, or the whole name without one (`Dockerfile`).

<a id="interface-readTargetWebUrl"></a>

**`readTargetWebUrl`** · `src/frontend/features/conversation/tools/format.ts:115-124` · function · ×1 files · ×1 uses

```ts
export function readTargetWebUrl(target: string): string | null
```

The page a `read` of an http(s) URL fetched, without read selectors such as `:raw` or `:10-20`.

<a id="interface-safeJson"></a>

**`safeJson`** · `src/frontend/features/conversation/tools/format.ts:66-72` · function · ×1 files · ×3 uses

```ts
export function safeJson(value: unknown): string
```

JSON text of a value, empty when it cannot be serialized.

<a id="interface-shellOutcome"></a>

**`shellOutcome`** · `src/frontend/features/conversation/tools/format.ts:27-31` · function · ×1 files · ×1 uses

```ts
export function shellOutcome(output: string): string | null
```

How a failed shell command ended, from the status line Pi puts last in its output; null when it says nothing.
