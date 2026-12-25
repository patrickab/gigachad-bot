# `src/frontend/features/conversation/tools/types.ts`

Defines the shape of a tool call and its result that tool rows in the chat and agent transcripts read.

The shapes follow the protocol of Pi, the agent engine; the chat converts its own tool calls to them so both can share the same rows.

Consumes:
- The nested call shape of the threads domain code

Provides:
- One contract for tool calls and runs, which the agent thread feature re-exports

Facts:
- A result holds the latest partial output while the tool runs and the final one only after it ends
- The type allows an image in a result, by the sha256 of its bytes or as inline base64, but the chat and the agent thread transcript fill a result with text blocks alone

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/chat/toolRun.tsx`](../../chat/toolRun.tsx.md)
- [`src/frontend/features/conversation/tools/RowFigures.tsx`](RowFigures.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/ToolRowFrame.tsx`](ToolRowFrame.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](format.ts.md)
- [`src/frontend/features/conversation/tools/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/pi/types.ts`](../../pi/types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolRun`](#interface-ToolRun) | interface | ×8 | ×10 | Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events. | `src/frontend/features/conversation/tools/types.ts:15-23` |
| [`ToolCall`](#interface-ToolCall) | interface | ×6 | ×14 | `nestedCalls`: the calls the tool made while it ran (a codemode script's), as the thread transcript carries them. | `src/frontend/features/conversation/tools/types.ts:12` |
| [`ImageContent`](#interface-ImageContent) | interface | ×2 | ×2 |  | `src/frontend/features/conversation/tools/types.ts:5` |
| [`TextContent`](#interface-TextContent) | interface | ×2 | ×2 |  | `src/frontend/features/conversation/tools/types.ts:4` |
| [`MediaImage`](#interface-MediaImage) | interface | ×0 | ×0 | A tool-result image stored under the sha256 of its bytes. | `src/frontend/features/conversation/tools/types.ts:7` |
| [`ToolImage`](#interface-ToolImage) | type | ×0 | ×0 | An image block of a tool result: a stored one, or inline base64 when genai-host could not store it. | `src/frontend/features/conversation/tools/types.ts:9` |

<a id="interface-ToolRun"></a>

**`ToolRun`** · `src/frontend/features/conversation/tools/types.ts:15-23` · interface · ×8 files · ×10 uses

```ts
export interface ToolRun
```

Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events.

<a id="interface-ToolCall"></a>

**`ToolCall`** · `src/frontend/features/conversation/tools/types.ts:12` · interface · ×6 files · ×14 uses

```ts
export interface ToolCall
```

`nestedCalls`: the calls the tool made while it ran (a codemode script's), as the thread transcript carries them.

<a id="interface-ImageContent"></a>

**`ImageContent`** · `src/frontend/features/conversation/tools/types.ts:5` · interface · ×2 files · ×2 uses

```ts
export interface ImageContent
```

<a id="interface-TextContent"></a>

**`TextContent`** · `src/frontend/features/conversation/tools/types.ts:4` · interface · ×2 files · ×2 uses

```ts
export interface TextContent
```

<a id="interface-MediaImage"></a>

**`MediaImage`** · `src/frontend/features/conversation/tools/types.ts:7` · interface · ×0 files · ×0 uses

```ts
export interface MediaImage
```

A tool-result image stored under the sha256 of its bytes.

<a id="interface-ToolImage"></a>

**`ToolImage`** · `src/frontend/features/conversation/tools/types.ts:9` · type · ×0 files · ×0 uses

```ts
export type ToolImage
```

An image block of a tool result: a stored one, or inline base64 when genai-host could not store it.
