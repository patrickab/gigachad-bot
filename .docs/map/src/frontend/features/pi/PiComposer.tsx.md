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
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/pi/HeldSession.tsx`](HeldSession.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiInsertion`](#interface-PiInsertion) | interface | ×5 | ×7 | Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from… | `src/frontend/features/pi/PiComposer.tsx:71-76` |
| [`PiComposer`](#interface-PiComposer) | function | ×2 | ×3 | gigachad's composer driving Pi: `/` lists Pi's commands, `@` the files of `files`, `!cmd`/`!!cmd` run in the shell,… | `src/frontend/features/pi/PiComposer.tsx:131-241` |
| [`PiSubmit`](#interface-PiSubmit) | interface | ×1 | ×4 | One composer send: what it does, its images, and how it queues while a run streams (Ctrl+Enter steers, Alt+Enter… | `src/frontend/features/pi/PiComposer.tsx:26-30` |
| [`imageOf`](#interface-imageOf) | function | ×1 | ×1 | `attachment` (an image) as a Pi image block. | `src/frontend/features/pi/PiComposer.tsx:47-56` |

<a id="interface-PiInsertion"></a>

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:71-76` · interface · ×5 files · ×7 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from the next.

- `text` with a `label` is staged as a composer chip, without one it is appended to the draft
- `files` are attached like pasted files, images go to Pi as image blocks, videos are mentioned like pasted ones

<a id="interface-PiComposer"></a>

**`PiComposer`** · `src/frontend/features/pi/PiComposer.tsx:131-241` · function · ×2 files · ×3 uses

```tsx
export function PiComposer({ sessionKey, files: fileScope, running, disabled, commands, dialog, queue, notices, statusLines, editorText, roster, insertion = null, onInserted, leading, trailing, onSubmit, onAbort, onAnswerDialog }: PiComposerProps)
```

gigachad's composer driving Pi: `/` lists Pi's commands, `@` the files of `files`, `!cmd`/`!!cmd` run in the shell, `/compact` compacts.

- While a run streams Ctrl+Enter steers, Alt+Enter queues a follow-up, Esc (or Stop) aborts and takes queued messages back into the draft
- Composer chips join prompts, a `!` command leaves them staged for the next message
- `insertion` goes into the composer once, as soon as it is enabled (`PiInsertion`), `onInserted` follows
- `select`/`confirm` dialogs pick in the composer's menu, `input`/`editor` dialogs take the next send as their answer
- Queued steering and follow-ups, extension status lines and notices sit above it
- A pasted, dropped or attached video is stored in the session folder's `.pi/pastes/` and mentioned as `@<path>`,
  the user's Pi extension `~/.pi/agent/extensions/video-paste.ts` (from `~/.os`) turns the mention into frames

<a id="interface-PiSubmit"></a>

**`PiSubmit`** · `src/frontend/features/pi/PiComposer.tsx:26-30` · interface · ×1 files · ×4 uses

```tsx
export interface PiSubmit
```

One composer send: what it does, its images, and how it queues while a run streams (Ctrl+Enter steers, Alt+Enter follows up).

<a id="interface-imageOf"></a>

**`imageOf`** · `src/frontend/features/pi/PiComposer.tsx:47-56` · function · ×1 files · ×1 uses

```tsx
export async function imageOf(attachment: Attachment): Promise<ImageContent>
```

`attachment` (an image) as a Pi image block.
