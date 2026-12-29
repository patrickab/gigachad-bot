# `src/frontend/features/conversation/tools`

Shows the tool calls of chats and agent threads: status rows, input, output, diffs, and tool-specific displays.

A tool call is an action a model takes while answering, such as running a command or editing a file. The desktop chat and agent threads show these calls through the same rows; the chat first converts its own calls to the shape used by Pi, the agent engine.

For each call the transcript asks the registry in `renderers.ts` whether a feature registered its own display for that tool, as codemode, factory and memory do. Otherwise the default row in `ToolCallRow.tsx` shows a preview and expands to the input and the output; when a finished call did not fail and its result carries a diff that can be parsed, a side-by-side diff takes the place of the output. The default row and the factory and memory rows all fill one frame, `ToolRowFrame.tsx`, which shows the call's state and opens and closes the details. In agent threads consecutive reasoning and tool calls are folded behind a line with their counts, except the latest ones of a turn that is still running; calls of the `read` tool stay outside the fold.

## Boundaries

- A tool display registers itself when its file is imported: without that import the default row appears silently
- Tool arguments are untrusted model output and incomplete while streaming, so every reader must check types
- Updated runs and nested calls must arrive as new objects, or the memoized default row does not redraw

## Where to change

- Give a tool its own display: `src/frontend/features/conversation/tools/CodemodeTool.tsx`, `src/frontend/features/conversation/tools/renderers.ts`
- Change how every tool row looks or opens: state, header, details panel: `src/frontend/features/conversation/tools/ToolRowFrame.tsx`, `src/frontend/features/conversation/tools/tools.css`
- Change a tool's icon category or preview text: `src/frontend/features/conversation/tools/format.ts`
- Support another diff format in tool results: `src/frontend/features/conversation/tools/patch.ts`

## Parent

- [`src/frontend/features/conversation/`](../conversation.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`CodemodeTool.tsx`](tools/CodemodeTool.tsx.md)     | Shows a codemode call, a script an agent runs, with its script as highlighted JavaScript. |
| [`DiffView.tsx`](tools/DiffView.tsx.md)             | Draws what an opened tool call shows: a file change, a file's text, a shell command or terminal output. |
| [`ProcessDetails.tsx`](tools/ProcessDetails.tsx.md) | The folded "Process details" line that hides an agent turn's reasoning and non-read tool calls behind their counts. |
| [`RowFigures.tsx`](tools/RowFigures.tsx.md)         | Shows the result size and run time at the end of a tool call's row. |
| [`ToolCallRow.tsx`](tools/ToolCallRow.tsx.md)       | The default row for one tool call in a conversation: status and preview, expandable to its input and output. |
| [`ToolRowFrame.tsx`](tools/ToolRowFrame.tsx.md)     | The shared collapsible frame of a tool call's row, and the one place that reads a run's result text. |
| [`format.ts`](tools/format.ts.md)                   | Turns a tool call's name, arguments and run time into the category, preview, command and duration texts its row shows. |
| [`patch.ts`](tools/patch.ts.md)                     | Parses diff text from tool results into paired left and right lines for the side-by-side diff view. |
| [`renderers.ts`](tools/renderers.ts.md)             | The registry through which a feature gives a tool its own display in chat and agent transcripts. |
| [`terminalText.ts`](tools/terminalText.ts.md)       | A tool's output as coloured lines: by its ANSI colours when it has any, else by meaning (errors, passes, paths, diffs). |
| [`tools.css`](tools/tools.css.md)                   | Styles for tool call rows, their expanded details and diffs, and the folded "Process details" line. |
| [`types.ts`](tools/types.ts.md)                     | Defines the shape of a tool call and its result that tool rows in the chat and agent transcripts read. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/features/chat/`](../chat.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/pi/findings/`](../pi/findings.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolRun`](tools/types.ts.md#interface-ToolRun) | interface | ×4 | ×4 | Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events. | `src/frontend/features/conversation/tools/types.ts:15-23` |
| [`registerToolRenderer`](tools/renderers.ts.md#interface-registerToolRenderer) | function | ×4 | ×3 | Render `toolName`'s calls with `render`, replacing an earlier registration. | `src/frontend/features/conversation/tools/renderers.ts:16-18` |
| [`ToolCall`](tools/types.ts.md#interface-ToolCall) | interface | ×3 | ×3 | `nestedCalls`: the calls the tool made while it ran. | `src/frontend/features/conversation/tools/types.ts:12` |
| [`renderToolCall`](tools/renderers.ts.md#interface-renderToolCall) | function | ×3 | ×2 | `call` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/conversation/tools/renderers.ts:21-24` |
| [`ImageContent`](tools/types.ts.md#interface-ImageContent) | interface | ×2 | ×2 |  | `src/frontend/features/conversation/tools/types.ts:5` |
| [`PairedResult`](tools/DiffView.tsx.md#interface-PairedResult) | function | ×2 | ×3 | A tool's text output; `isError`: all of it is the error message. | `src/frontend/features/conversation/tools/DiffView.tsx:163-175` |
| [`RowFigures`](tools/RowFigures.tsx.md#interface-RowFigures) | function | ×2 | ×2 | Both cells stand in every row, also empty, so the figures of all rows align | `src/frontend/features/conversation/tools/RowFigures.tsx:13-26` |
| [`ToolCallRow`](tools/ToolCallRow.tsx.md#interface-ToolCallRow) | constant | ×2 | ×2 |  | `src/frontend/features/conversation/tools/ToolCallRow.tsx:170-257` |
| [`ToolRowFrame`](tools/ToolRowFrame.tsx.md#interface-ToolRowFrame) | function | ×2 | ×4 |  | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:37-101` |
| [`ProcessDetails`](tools/ProcessDetails.tsx.md#interface-ProcessDetails) | function | ×1 | ×2 | `children` renders only while expanded, `folded` below the toggle only while not; `forceOpen` holds it open. | `src/frontend/features/conversation/tools/ProcessDetails.tsx:31-53` |
| [`ProcessSummary`](tools/ProcessDetails.tsx.md#interface-ProcessSummary) | function | ×1 | ×1 | A collapsed turn's counts alone, with nothing to open. | `src/frontend/features/conversation/tools/ProcessDetails.tsx:21-28` |
| [`ShellCommand`](tools/DiffView.tsx.md#interface-ShellCommand) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/DiffView.tsx:131-139` |
| [`TextContent`](tools/types.ts.md#interface-TextContent) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/tools/types.ts:4` |
| [`runResultText`](tools/ToolRowFrame.tsx.md#interface-runResultText) | function | ×1 | ×3 | The result's text, null before there is one; a long one is shortened. | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:12-15` |
| [`toolBaseName`](tools/format.ts.md#interface-toolBaseName) | function | ×1 | ×1 | The tool's own name: an MCP tool's (`mcp__&lt;server>__&lt;tool>`) without its server. | `src/frontend/features/conversation/tools/format.ts:11-13` |

**`ToolRun`** · `src/frontend/features/conversation/tools/types.ts:15-23` · interface · ×4 files · ×4 uses

```ts
export interface ToolRun
```

Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events.

**`registerToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:16-18` · function · ×4 files · ×3 uses

```ts
export function registerToolRenderer(toolName: string, render: ToolRenderer): void
```

Render `toolName`'s calls with `render`, replacing an earlier registration.

**`ToolCall`** · `src/frontend/features/conversation/tools/types.ts:12` · interface · ×3 files · ×3 uses

```ts
export interface ToolCall
```

`nestedCalls`: the calls the tool made while it ran.

**`renderToolCall`** · `src/frontend/features/conversation/tools/renderers.ts:21-24` · function · ×3 files · ×2 uses

```ts
export function renderToolCall(call: ToolCall, run: ToolRun | undefined, fallback: () => ReactNode): ReactNode
```

`call` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one.

**`ImageContent`** · `src/frontend/features/conversation/tools/types.ts:5` · interface · ×2 files · ×2 uses

```ts
export interface ImageContent
```

**`PairedResult`** · `src/frontend/features/conversation/tools/DiffView.tsx:163-175` · function · ×2 files · ×3 uses

```tsx
export function PairedResult({ text, isEmpty, isError, keep = "end" }: { text: string; isEmpty: boolean; isError: boolean; keep?: "start" | "end" })
```

A tool's text output; `isError`: all of it is the error message.

**`RowFigures`** · `src/frontend/features/conversation/tools/RowFigures.tsx:13-26` · function · ×2 files · ×2 uses

```tsx
export function RowFigures({ run }: { run: ToolRun | undefined })
```

Both cells stand in every row, also empty, so the figures of all rows align

**`ToolCallRow`** · `src/frontend/features/conversation/tools/ToolCallRow.tsx:170-257` · constant · ×2 files · ×2 uses

```tsx
export const ToolCallRow
```

**`ToolRowFrame`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:37-101` · function · ×2 files · ×4 uses

```tsx
export function ToolRowFrame({ run, streaming = false, icon: Icon, category, name, preview, onPreviewClick, stages, trailing, open, onOpenChange, children }: ToolRowFrameProps)
```

**`ProcessDetails`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:31-53` · function · ×1 files · ×2 uses

```tsx
export function ProcessDetails({ messageCount, toolCallCount, forceOpen = false, folded, children }: { messageCount: number; toolCallCount: number; forceOpen?: boolean; folded?: ReactNode; children: () => ReactNode }): JSX.Element
```

`children` renders only while expanded, `folded` below the toggle only while not; `forceOpen` holds it open.

**`ProcessSummary`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:21-28` · function · ×1 files · ×1 uses

```tsx
export function ProcessSummary({ messageCount, toolCallCount }: { messageCount: number; toolCallCount: number }): JSX.Element
```

A collapsed turn's counts alone, with nothing to open.

**`ShellCommand`** · `src/frontend/features/conversation/tools/DiffView.tsx:131-139` · function · ×1 files · ×1 uses

```tsx
export function ShellCommand({ command }: { command: string })
```

**`TextContent`** · `src/frontend/features/conversation/tools/types.ts:4` · interface · ×1 files · ×1 uses

```ts
export interface TextContent
```

**`runResultText`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:12-15` · function · ×1 files · ×3 uses

```tsx
export function runResultText(run: ToolRun | undefined): string | null
```

The result's text, null before there is one; a long one is shortened.

**`toolBaseName`** · `src/frontend/features/conversation/tools/format.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function toolBaseName(name: string): string
```

The tool's own name: an MCP tool's (`mcp__<server>__<tool>`) without its server.
