# `src/frontend/features/chat/toolCalls.ts`

?

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/attachments.ts`](attachments.ts.md)
- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](toolRenderers.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toolPayload`](#interface-toolPayload) | function | ×3 | ×3 | The only place a tool name is read. Another citing tool joins the `sources` case. | `src/frontend/features/chat/toolCalls.ts:16-53` |

<a id="interface-toolPayload"></a>

**`toolPayload`** · `src/frontend/features/chat/toolCalls.ts:16-53` · function · ×3 files · ×3 uses

```ts
export function toolPayload(call: ToolCallRecord): ToolPayload
```

The only place a tool name is read. Another citing tool joins the `sources` case.
