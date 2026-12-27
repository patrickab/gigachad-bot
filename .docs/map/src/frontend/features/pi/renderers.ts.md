# `src/frontend/features/pi/renderers.ts`

Lets a feature register its own card for a Pi extension's custom messages or for a tool call in the transcript.

Pi extensions can put custom messages into a conversation; this is where native UI for them is plugged in. A registration is translated into the thread item registry that every harness (agent runtime) shares, so the transcript needs no Pi-specific path.

Consumes:
- Pi harness items of type `custom/<customType>` whose payload carries `content`, `details`, `display` and `timestamp`
- The shared thread item registry, which holds the message renderers, and the chat's tool renderer registry, which is only re-exported here

Provides:
- Message renderers per custom type; a renderer passes on an item by returning `next()`
- The plain text of a message's content, with non-text blocks left out

Invariants:
- Message renderers are registered for the harness `pi` only: another harness's custom items never reach them

Facts:
- The harness name `pi` here is that of session files read from disk and of old transcripts; running threads have the harness `pi-bare`
- The Pi engine makes no item of an extension's custom message, so these renderers draw only session files and old transcripts, never a running engine thread
- A payload that is no object is rendered as an empty, displayed message with timestamp 0 instead of failing
- `display` counts as true unless the payload says exactly false
- The payload's `content` is cast, not validated: a renderer can receive a malformed shape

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
- [`src/frontend/features/pi/ZettelkastenEdit.tsx`](ZettelkastenEdit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerMessageRenderer`](#interface-registerMessageRenderer) | function | ×5 | ×6 | Render `custom` messages of `customType` with `render`, in place of an earlier registration of that type. | `src/frontend/features/pi/renderers.ts:23-25` |
| [`registerToolRenderer`](../conversation/tools/renderers.ts.md#interface-registerToolRenderer) | re-export | ×3 | ×3 | from src/frontend/features/conversation/tools/renderers.ts | `src/frontend/features/pi/renderers.ts:18` |
| [`textOf`](#interface-textOf) | function | ×3 | ×4 | Plain text of a user or custom message's content. | `src/frontend/features/pi/renderers.ts:36-39` |
| [`MessageRenderer`](#interface-MessageRenderer) | type | ×0 | ×0 |  | `src/frontend/features/pi/renderers.ts:20` |
| [`renderToolCall`](../conversation/tools/renderers.ts.md#interface-renderToolCall) | re-export | ×0 | ×0 | from src/frontend/features/conversation/tools/renderers.ts | `src/frontend/features/pi/renderers.ts:18` |

<a id="interface-registerMessageRenderer"></a>

**`registerMessageRenderer`** · `src/frontend/features/pi/renderers.ts:23-25` · function · ×5 files · ×6 uses

```ts
export function registerMessageRenderer(customType: string, render: MessageRenderer): void
```

Render `custom` messages of `customType` with `render`, in place of an earlier registration of that type.

<a id="interface-registerToolRenderer"></a>

**`registerToolRenderer`** · `src/frontend/features/pi/renderers.ts:18` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md#interface-registerToolRenderer)

<a id="interface-textOf"></a>

**`textOf`** · `src/frontend/features/pi/renderers.ts:36-39` · function · ×3 files · ×4 uses

```ts
export function textOf(content: string | { type: string; text?: string }[]): string
```

Plain text of a user or custom message's content.

<a id="interface-MessageRenderer"></a>

**`MessageRenderer`** · `src/frontend/features/pi/renderers.ts:20` · type · ×0 files · ×0 uses

```ts
export type MessageRenderer
```

<a id="interface-renderToolCall"></a>

**`renderToolCall`** · `src/frontend/features/pi/renderers.ts:18` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md#interface-renderToolCall)
