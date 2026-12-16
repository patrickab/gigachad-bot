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
| [`ToolRun`](#interface-ToolRun) | interface | ×11 | ×35 | Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events. | `src/frontend/features/conversation/tools/types.ts:13-19` |
| [`ImageContent`](#interface-ImageContent) | interface | ×7 | ×13 |  | `src/frontend/features/conversation/tools/types.ts:4` |
| [`ToolCall`](#interface-ToolCall) | interface | ×6 | ×10 |  | `src/frontend/features/conversation/tools/types.ts:10` |
| [`TextContent`](#interface-TextContent) | interface | ×4 | ×9 |  | `src/frontend/features/conversation/tools/types.ts:3` |
| [`ToolImage`](#interface-ToolImage) | type | ×2 | ×5 | An image block of a tool result: a stored one, or inline base64 when pi-host could not store it. | `src/frontend/features/conversation/tools/types.ts:8` |
| [`MediaImage`](#interface-MediaImage) | interface | ×1 | ×0 | A tool-result image as pi-host sends it: stored under the sha256 of its bytes, fetched from `/api/pi/media/&lt;hash>`… | `src/frontend/features/conversation/tools/types.ts:6` |

<a id="interface-ToolRun"></a>

**`ToolRun`** · `src/frontend/features/conversation/tools/types.ts:13-19` · interface · ×11 files · ×35 uses

```ts
export interface ToolRun
```

Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events.

<a id="interface-ImageContent"></a>

**`ImageContent`** · `src/frontend/features/conversation/tools/types.ts:4` · interface · ×7 files · ×13 uses

```ts
export interface ImageContent
```

<a id="interface-ToolCall"></a>

**`ToolCall`** · `src/frontend/features/conversation/tools/types.ts:10` · interface · ×6 files · ×10 uses

```ts
export interface ToolCall
```

<a id="interface-TextContent"></a>

**`TextContent`** · `src/frontend/features/conversation/tools/types.ts:3` · interface · ×4 files · ×9 uses

```ts
export interface TextContent
```

<a id="interface-ToolImage"></a>

**`ToolImage`** · `src/frontend/features/conversation/tools/types.ts:8` · type · ×2 files · ×5 uses

```ts
export type ToolImage
```

An image block of a tool result: a stored one, or inline base64 when pi-host could not store it.

<a id="interface-MediaImage"></a>

**`MediaImage`** · `src/frontend/features/conversation/tools/types.ts:6` · interface · ×1 files · ×0 uses

```ts
export interface MediaImage
```

A tool-result image as pi-host sends it: stored under the sha256 of its bytes, fetched from `/api/pi/media/<hash>` (`piMediaUrl`).
