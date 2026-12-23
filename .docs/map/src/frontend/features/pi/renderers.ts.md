# `src/frontend/features/pi/renderers.ts`

Registers Pi custom-message renderers as thread item renderers and re-exports the shared tool renderer registry.

registerMessageRenderer adds a renderer to the thread item registry for Pi harness items of type custom/<customType>, turning the item's payload into the CustomMessage the renderer reads; ThreadTranscript renders through that registry.

Consumes:
- registerItemRenderer and HarnessItem from features/threads/renderers
- tool renderer registry from features/conversation/tools/renderers
- CustomMessage type

Provides:
- registerMessageRenderer and the MessageRenderer type
- registerToolRenderer and renderToolCall re-exports
- textOf

Invariants:
- A later registration of the same customType wins (the item registry takes the last match)
- A payload's display is true unless explicitly false; missing content becomes an empty string

Facts:
- Defines its own PI_HARNESS = 'pi' next to lib/domain/threads PI_HARNESS

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/threads/renderers.ts`](../threads/renderers.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](BrainstormDiffNotice.tsx.md)
- [`src/frontend/features/pi/FactoryNotices.tsx`](FactoryNotices.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/MemoryTool.tsx`](MemoryTool.tsx.md)
- [`src/frontend/features/pi/ShellNotices.tsx`](ShellNotices.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](SubagentMessages.tsx.md)
- [`src/frontend/features/pi/VideoPreview.tsx`](VideoPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerMessageRenderer`](#interface-registerMessageRenderer) | function | ×5 | ×6 | Render `custom` messages of `customType` with `render`, in place of an earlier registration of that type. | `src/frontend/features/pi/renderers.ts:23-25` |
| [`textOf`](#interface-textOf) | function | ×3 | ×4 | Plain text of a user or custom message's content. | `src/frontend/features/pi/renderers.ts:36-39` |
| [`registerToolRenderer`](../conversation/tools/renderers.ts.md#interface-registerToolRenderer) | re-export | ×2 | ×2 | from src/frontend/features/conversation/tools/renderers.ts | `src/frontend/features/pi/renderers.ts:18` |
| [`MessageRenderer`](#interface-MessageRenderer) | type | ×0 | ×0 |  | `src/frontend/features/pi/renderers.ts:20` |
| [`renderToolCall`](../conversation/tools/renderers.ts.md#interface-renderToolCall) | re-export | ×0 | ×0 | from src/frontend/features/conversation/tools/renderers.ts | `src/frontend/features/pi/renderers.ts:18` |

<a id="interface-registerMessageRenderer"></a>

**`registerMessageRenderer`** · `src/frontend/features/pi/renderers.ts:23-25` · function · ×5 files · ×6 uses

```ts
export function registerMessageRenderer(customType: string, render: MessageRenderer): void
```

Render `custom` messages of `customType` with `render`, in place of an earlier registration of that type.

<a id="interface-textOf"></a>

**`textOf`** · `src/frontend/features/pi/renderers.ts:36-39` · function · ×3 files · ×4 uses

```ts
export function textOf(content: string | { type: string; text?: string }[]): string
```

Plain text of a user or custom message's content.

<a id="interface-registerToolRenderer"></a>

**`registerToolRenderer`** · `src/frontend/features/pi/renderers.ts:18` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md#interface-registerToolRenderer)

<a id="interface-MessageRenderer"></a>

**`MessageRenderer`** · `src/frontend/features/pi/renderers.ts:20` · type · ×0 files · ×0 uses

```ts
export type MessageRenderer
```

<a id="interface-renderToolCall"></a>

**`renderToolCall`** · `src/frontend/features/pi/renderers.ts:18` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md#interface-renderToolCall)
