# `src/frontend/lib/toolCalls.ts`

Reads tool-call records into the payload each renderer needs; the one place that knows tool names and their detail keys.

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/domain/types.ts`](domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/attachments.ts`](../features/chat/attachments.ts.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../features/chat/toolRenderers.tsx.md)
- [`src/frontend/lib/chatTurn.ts`](chatTurn.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toolPayload`](#interface-toolPayload) | function | ×3 | ×3 | The only place a tool name is read. Another citing tool joins the `sources` case. | `src/frontend/lib/toolCalls.ts:18-44` |

<a id="interface-toolPayload"></a>

**`toolPayload`** · `src/frontend/lib/toolCalls.ts:18-44` · function · ×3 files · ×3 uses

```ts
export function toolPayload(call: ToolCallRecord): ToolPayload
```

The only place a tool name is read. Another citing tool joins the `sources` case.
