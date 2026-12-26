# `src/frontend/lib/toolCalls.ts`

Reads a chat's tool calls into the data each renderer shows: sources, plots, diagrams, mind maps

The chat shows each tool's result in its own way. This file maps each tool's name to the shape of its details, so the renderers and the chat turn need not know them.

Consumes:
- Tool-call records as the backend streams and stores them

Provides:
- A typed payload per tool family, with missing or malformed main content given as null

Invariants:
- A new tool gets its case here, else its details do not show; its label, icon and default belong in the chat's tool table

Facts:
- An unknown name, for example from an older saved chat, becomes a generic payload and never an error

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
| [`toolPayload`](#interface-toolPayload) | function | ×3 | ×3 | The only place a tool name is read. Another citing tool joins the `sources` case. | `src/frontend/lib/toolCalls.ts:18-45` |

<a id="interface-toolPayload"></a>

**`toolPayload`** · `src/frontend/lib/toolCalls.ts:18-45` · function · ×3 files · ×3 uses

```ts
export function toolPayload(call: ToolCallRecord): ToolPayload
```

The only place a tool name is read. Another citing tool joins the `sources` case.
