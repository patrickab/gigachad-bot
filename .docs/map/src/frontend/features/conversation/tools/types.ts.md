# `src/frontend/features/conversation/tools/types.ts`

A tool call and its run as a tool row reads them: Pi's protocol shapes (`features/pi/types.ts` re-exports them), which…

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imported by

- [`src/frontend/features/chat/toolRun.tsx`](../../chat/toolRun.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](format.ts.md)
- [`src/frontend/features/conversation/tools/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/pi/types.ts`](../../pi/types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolCall`](#interface-ToolCall) | interface | ×6 | ×10 |  | `src/frontend/features/conversation/tools/types.ts:10` |
| [`ToolRun`](#interface-ToolRun) | interface | ×6 | ×8 | Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events. | `src/frontend/features/conversation/tools/types.ts:13-19` |
| [`TextContent`](#interface-TextContent) | interface | ×3 | ×6 |  | `src/frontend/features/conversation/tools/types.ts:3` |
| [`ImageContent`](#interface-ImageContent) | interface | ×2 | ×4 |  | `src/frontend/features/conversation/tools/types.ts:4` |
| [`MediaImage`](#interface-MediaImage) | interface | ×1 | ×0 | A tool-result image stored under the sha256 of its bytes. | `src/frontend/features/conversation/tools/types.ts:6` |
| [`ToolImage`](#interface-ToolImage) | type | ×1 | ×1 | An image block of a tool result: a stored one, or inline base64 when pi-host could not store it. | `src/frontend/features/conversation/tools/types.ts:8` |

<a id="interface-ToolCall"></a>

**`ToolCall`** · `src/frontend/features/conversation/tools/types.ts:10` · interface · ×6 files · ×10 uses

```ts
export interface ToolCall
```

<a id="interface-ToolRun"></a>

**`ToolRun`** · `src/frontend/features/conversation/tools/types.ts:13-19` · interface · ×6 files · ×8 uses

```ts
export interface ToolRun
```

Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events.

<a id="interface-TextContent"></a>

**`TextContent`** · `src/frontend/features/conversation/tools/types.ts:3` · interface · ×3 files · ×6 uses

```ts
export interface TextContent
```

<a id="interface-ImageContent"></a>

**`ImageContent`** · `src/frontend/features/conversation/tools/types.ts:4` · interface · ×2 files · ×4 uses

```ts
export interface ImageContent
```

<a id="interface-MediaImage"></a>

**`MediaImage`** · `src/frontend/features/conversation/tools/types.ts:6` · interface · ×1 files · ×0 uses

```ts
export interface MediaImage
```

A tool-result image stored under the sha256 of its bytes.

<a id="interface-ToolImage"></a>

**`ToolImage`** · `src/frontend/features/conversation/tools/types.ts:8` · type · ×1 files · ×1 uses

```ts
export type ToolImage
```

An image block of a tool result: a stored one, or inline base64 when pi-host could not store it.
