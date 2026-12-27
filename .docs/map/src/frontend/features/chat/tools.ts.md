# `src/frontend/features/chat/tools.ts`

The table of tools a chat can offer the model, with their labels, icons and which are on by default.

The composer's tool menu lists this table in its order; tool calls in the transcript take their label and icon from it.

Consumes:
- The names of the retired memory tools

Provides:
- Labels, icons and defaults of every chat tool
- A label and icon for any saved call, also of tools no longer offered

Facts:
- The workspace agent stays off by default because it executes code and persists state
- Saved chats still hold calls of the retired memory tools, so their label must stay
- An unknown tool shows its raw name with a neutral icon

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/lib/domain/memoryTool.ts`](../../lib/domain/memoryTool.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](toolRenderers.tsx.md)
- [`src/frontend/features/chat/useEnabledTools.ts`](useEnabledTools.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toolDisplay`](#interface-toolDisplay) | function | ×2 | ×2 | Icon and card label of a saved call's tool. A tool without an entry gets a label from its name and a neutral icon. | `src/frontend/features/chat/tools.ts:70-72` |
| [`chatTools`](#interface-chatTools) | function | ×1 | ×2 | The offered tools as the menu lists them: the known ones first. Until the server has answered (undefined) the known… | `src/frontend/features/chat/tools.ts:41-48` |
| [`TOOLS`](#interface-TOOLS) | constant | ×0 | ×0 | The tools with a look of their own, in the menu's order. | `src/frontend/features/chat/tools.ts:22-30` |

<a id="interface-toolDisplay"></a>

**`toolDisplay`** · `src/frontend/features/chat/tools.ts:70-72` · function · ×2 files · ×2 uses

```ts
export function toolDisplay(name: string): ToolDisplay
```

Icon and card label of a saved call's tool. A tool without an entry gets a label from its name and a neutral icon.

<a id="interface-chatTools"></a>

**`chatTools`** · `src/frontend/features/chat/tools.ts:41-48` · function · ×1 files · ×2 uses

```ts
export function chatTools(offered: readonly string[] | undefined): readonly ToolMeta[]
```

The offered tools as the menu lists them: the known ones first. Until the server has answered (undefined) the known ones stand in.

<a id="interface-TOOLS"></a>

**`TOOLS`** · `src/frontend/features/chat/tools.ts:22-30` · constant · ×0 files · ×0 uses

```ts
export const TOOLS: readonly ToolMeta[]
```

The tools with a look of their own, in the menu's order.
