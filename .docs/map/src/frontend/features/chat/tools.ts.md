# `src/frontend/features/chat/tools.ts`

Defines how chat tools look and start: their labels, icons and whether they are on by default.

The server says which tools exist; this table adds the look of the known ones and their order in the composer's tool menu. Tool calls in the transcript take their label and icon from it, also calls of retired tools in saved chats.

Consumes:
- The offered tool names from genai-host: `CHAT_TOOLS`, plus `HOST_CHAT_TOOLS` for a login with host access (`genai-host/src/tools/chatTools.ts`)

Provides:
- Labels, icons and defaults of the offered chat tools, known ones first
- A label and icon for any saved call, also of tools no longer offered

Facts:
- An offered tool without an entry gets a label from its name, a neutral icon and starts enabled
- The memory tools are not listed before the server has answered, because only some logins get them
- Saved chats still hold calls of retired tools, so their labels must stay; a name without one gets a label from the name

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imported by

- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](toolRenderers.tsx.md)
- [`src/frontend/features/chat/useEnabledTools.ts`](useEnabledTools.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toolDisplay`](#interface-toolDisplay) | function | ×2 | ×2 |  | `src/frontend/features/chat/tools.ts:60-62` |
| [`chatTools`](#interface-chatTools) | function | ×1 | ×2 | The offered tools, known ones first; while `offered` is undefined the known ones stand in. | `src/frontend/features/chat/tools.ts:36-43` |
| [`TOOLS`](#interface-TOOLS) | constant | ×0 | ×0 | In the menu's order. | `src/frontend/features/chat/tools.ts:17-25` |

<a id="interface-toolDisplay"></a>

**`toolDisplay`** · `src/frontend/features/chat/tools.ts:60-62` · function · ×2 files · ×2 uses

```ts
export function toolDisplay(name: string): ToolDisplay
```

<a id="interface-chatTools"></a>

**`chatTools`** · `src/frontend/features/chat/tools.ts:36-43` · function · ×1 files · ×2 uses

```ts
export function chatTools(offered: readonly string[] | undefined): readonly ToolMeta[]
```

The offered tools, known ones first; while `offered` is undefined the known ones stand in.

<a id="interface-TOOLS"></a>

**`TOOLS`** · `src/frontend/features/chat/tools.ts:17-25` · constant · ×0 files · ×0 uses

```ts
export const TOOLS: readonly ToolMeta[]
```

In the menu's order.
