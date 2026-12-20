# `src/frontend/features/pi/PiComposer.tsx`

The Pi tab's composer: `ChatInput` wired to a Pi session (prompts, `!` commands, steering and follow-ups, dialogs,…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](../chat/composer/ChatInput.tsx.md)
- [`src/frontend/features/chat/composer/CompletionMenu.tsx`](../chat/composer/CompletionMenu.tsx.md)
- [`src/frontend/features/chat/composer/composerChips.ts`](../chat/composer/composerChips.ts.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](../chat/composer/useComposerDraft.ts.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../editor/ShellTerminal.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiInsertion`](#interface-PiInsertion) | interface | ×5 | ×6 | Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from… | `src/frontend/features/pi/PiComposer.tsx:82-87` |
| [`PiComposer`](#interface-PiComposer) | function | ×2 | ×2 |  | `src/frontend/features/pi/PiComposer.tsx:149-263` |
| [`PiSubmit`](#interface-PiSubmit) | interface | ×2 | ×11 | One composer send: what it does, its images, and how it queues while a run streams (Ctrl+Enter steers, Alt+Enter… | `src/frontend/features/pi/PiComposer.tsx:37-41` |
| [`Notice`](#interface-Notice) | interface | ×1 | ×1 |  | `src/frontend/features/pi/PiComposer.tsx:20-26` |
| [`imageOf`](#interface-imageOf) | function | ×1 | ×1 | `attachment` (an image) as a Pi image block. | `src/frontend/features/pi/PiComposer.tsx:58-67` |
| [`QueueMode`](#interface-QueueMode) | type | ×0 | ×0 | How a message sent while a run streams is queued: delivered after the current tool calls, or once the run ends (F4). | `src/frontend/features/pi/PiComposer.tsx:29` |

<a id="interface-PiInsertion"></a>

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:82-87` · interface · ×5 files · ×6 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from the next.

- `text` with a `label` is staged as a composer chip, without one it is appended to the draft
- `files` are attached like pasted files, images go to Pi as image blocks, videos are mentioned like pasted ones

<a id="interface-PiComposer"></a>

**`PiComposer`** · `src/frontend/features/pi/PiComposer.tsx:149-263` · function · ×2 files · ×2 uses

```tsx
export function PiComposer({ sessionKey, files: fileScope, running, disabled, commands, dialog, queue, notices, statusLines, editorText, roster, insertion = null, onInserted, leading, trailing, onSubmit, onAbort, onAnswerDialog }: PiComposerProps)
```

<a id="interface-PiSubmit"></a>

**`PiSubmit`** · `src/frontend/features/pi/PiComposer.tsx:37-41` · interface · ×2 files · ×11 uses

```tsx
export interface PiSubmit
```

One composer send: what it does, its images, and how it queues while a run streams (Ctrl+Enter steers, Alt+Enter follows up).

<a id="interface-Notice"></a>

**`Notice`** · `src/frontend/features/pi/PiComposer.tsx:20-26` · interface · ×1 files · ×1 uses

```tsx
export interface Notice
```

<a id="interface-imageOf"></a>

**`imageOf`** · `src/frontend/features/pi/PiComposer.tsx:58-67` · function · ×1 files · ×1 uses

```tsx
export async function imageOf(attachment: Attachment): Promise<ImageContent>
```

`attachment` (an image) as a Pi image block.

<a id="interface-QueueMode"></a>

**`QueueMode`** · `src/frontend/features/pi/PiComposer.tsx:29` · type · ×0 files · ×0 uses

```tsx
export type QueueMode
```

How a message sent while a run streams is queued: delivered after the current tool calls, or once the run ends (F4).
