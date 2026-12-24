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
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)
- [`src/frontend/features/chat/EnabledToolsContext.tsx`](EnabledToolsContext.tsx.md)
- [`src/frontend/features/chat/composer/ComposerControls.tsx`](composer/ComposerControls.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](toolRenderers.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TOOLS`](#interface-TOOLS) | constant | ×2 | ×4 | The one place tool labels, icons and defaults live: composer, tool card and mode label all read this table, in this… | `src/frontend/features/chat/tools.ts:21-29` |
| [`toolDisplay`](#interface-toolDisplay) | function | ×2 | ×2 | Icon and card label of a saved call's tool. Unknown saved names keep the raw name and a neutral icon. | `src/frontend/features/chat/tools.ts:42-44` |

<a id="interface-TOOLS"></a>

**`TOOLS`** · `src/frontend/features/chat/tools.ts:21-29` · constant · ×2 files · ×4 uses

```ts
export const TOOLS: readonly ToolMeta[]
```

The one place tool labels, icons and defaults live: composer, tool card and mode label all
 read this table, in this order. The workspace agent stays opt-in because it executes code
 and persists state.

<a id="interface-toolDisplay"></a>

**`toolDisplay`** · `src/frontend/features/chat/tools.ts:42-44` · function · ×2 files · ×2 uses

```ts
export function toolDisplay(name: string): ToolDisplay
```

Icon and card label of a saved call's tool. Unknown saved names keep the raw name and a neutral icon.
