# `src/frontend/features/chat/tools.ts`

?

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
| [`availableTools`](#interface-availableTools) | function | ×2 | ×2 | The tools a login may enable: host-only tools need host access. | `src/frontend/features/chat/tools.ts:33-35` |
| [`toolDisplay`](#interface-toolDisplay) | function | ×2 | ×2 | Icon and card label of a saved call's tool. Unknown saved names keep the raw name and a neutral icon. | `src/frontend/features/chat/tools.ts:43-46` |
| [`TOOLS`](#interface-TOOLS) | constant | ×1 | ×4 | The one place tool labels, icons and defaults live: composer, tool card and mode label all read this table, in this… | `src/frontend/features/chat/tools.ts:20-30` |

<a id="interface-availableTools"></a>

**`availableTools`** · `src/frontend/features/chat/tools.ts:33-35` · function · ×2 files · ×2 uses

```ts
export function availableTools(hostAccess: boolean): readonly ToolMeta[]
```

The tools a login may enable: host-only tools need host access.

<a id="interface-toolDisplay"></a>

**`toolDisplay`** · `src/frontend/features/chat/tools.ts:43-46` · function · ×2 files · ×2 uses

```ts
export function toolDisplay(name: string): { icon: LucideIcon; label: string }
```

Icon and card label of a saved call's tool. Unknown saved names keep the raw name and a neutral icon.

<a id="interface-TOOLS"></a>

**`TOOLS`** · `src/frontend/features/chat/tools.ts:20-30` · constant · ×1 files · ×4 uses

```ts
export const TOOLS: readonly ToolMeta[]
```

The one place tool labels, icons and defaults live: composer, tool card and mode label all
 read this table, in this order. The workspace agent stays opt-in because it executes code
 and persists state. Learn sessions start on LearnHarness, which only host logins reach.
