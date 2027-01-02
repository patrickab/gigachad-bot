# `src/frontend/features/chat/tools.ts`

Defines how chat tools look and start: their labels, icons and whether they are on by default.

The server says which tools exist; this table adds the look of the known ones and their order in the composer's tool menu. Tool calls in the transcript take their label and icon from it, also calls of retired tools in saved chats.

Consumes:
- The offered tool names from genai-host: `CHAT_TOOLS`, plus `HOST_CHAT_TOOLS` for a login with host access (`genai-host/src/tools/chatTools.ts`)
- The user's saved tool choice from the user settings, handed in by the caller

Provides:
- Labels, icons and defaults of the offered chat tools, known ones first
- The tools a new chat starts with, from the saved choice or the defaults, for the desktop and the phone
- A label and icon for any saved call, also of tools no longer offered

Facts:
- A tool new to the saved choice starts by its default, or as the tool it follows
- An offered tool without an entry gets a label from its name, a neutral icon and starts enabled
- The memory tools are not listed before the server has answered, because only some logins get them
- Saved chats still hold calls of retired tools, so their labels must stay; a name without one gets a label from the name

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](toolRenderers.tsx.md)
- [`src/frontend/features/chat/useEnabledTools.ts`](useEnabledTools.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../mobile/chat/useChatSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`chatTools`](#interface-chatTools) | function | ×2 | ×3 | The offered tools, known ones first; while `offered` is undefined the known ones stand in. | `src/frontend/features/chat/tools.ts:37-44` |
| [`startingTools`](#interface-startingTools) | function | ×2 | ×3 | The user's saved choice, else the defaults; a tool new to that choice starts by default, or as the tool it follows. | `src/frontend/features/chat/tools.ts:47-56` |
| [`toolDisplay`](#interface-toolDisplay) | function | ×2 | ×2 |  | `src/frontend/features/chat/tools.ts:73-75` |
| [`TOOLS`](#interface-TOOLS) | constant | ×0 | ×0 | In the menu's order. | `src/frontend/features/chat/tools.ts:18-26` |

<a id="interface-chatTools"></a>

**`chatTools`** · `src/frontend/features/chat/tools.ts:37-44` · function · ×2 files · ×3 uses

```ts
export function chatTools(offered: readonly string[] | undefined): readonly ToolMeta[]
```

The offered tools, known ones first; while `offered` is undefined the known ones stand in.

<a id="interface-startingTools"></a>

**`startingTools`** · `src/frontend/features/chat/tools.ts:47-56` · function · ×2 files · ×3 uses

```ts
export function startingTools(tools: readonly ToolMeta[], saved: UserSettings["enabled_tools"]): string[]
```

The user's saved choice, else the defaults; a tool new to that choice starts by default, or as the tool it follows.

<a id="interface-toolDisplay"></a>

**`toolDisplay`** · `src/frontend/features/chat/tools.ts:73-75` · function · ×2 files · ×2 uses

```ts
export function toolDisplay(name: string): ToolDisplay
```

<a id="interface-TOOLS"></a>

**`TOOLS`** · `src/frontend/features/chat/tools.ts:18-26` · constant · ×0 files · ×0 uses

```ts
export const TOOLS: readonly ToolMeta[]
```

In the menu's order.
