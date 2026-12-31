# `src/frontend/features/pi/PiComposer.tsx`

The message box of agent threads: sends prompts, shell commands and attachments, and answers the agent's questions.

It adapts the message box that chats and agent threads share to a running coding agent. While the agent works, a message can steer the current run or wait as a follow-up, and Escape stops the run. Questions the agent asks are answered in the same box, and queued messages, notices and extension status lines sit above it.

Consumes:
- The shared message box (`features/conversation/composer`) with its draft, chips, completion menu and attachment handling
- The files of the repository or session folder for `@` completion, and the agent's commands plus the user's skills for `/` and `$`
- The waiting passage comments of the draft, which join a prompt
- Upload of pasted videos into the session folder, which returns the path to mention
- The enclosing tab's item and the session inbox's order, to move on to a neighbouring session

Provides:
- One submit per send: the action, its images with the attachments they came from, and how it queues during a run
- In an agent tab, Ctrl+Enter sends and then opens the inbox's next session in the tab; on an empty composer Ctrl+Enter and Alt+Enter only move on
- A report of each typed edit, so the owner can load the commands only then
- Insertion of quoted text, chips, files or stored attachments from outside, each applied once by its id
- The insertions that put a message back into a composer: one that failed elsewhere, or one taken off the queue to be changed
- Conversion of an image attachment into the image block the agent expects
- The start of the `send` performance record for a prompt sent while no run is under way, before its images are read; the thread view ends it

Invariants:
- A submit that settles `refused` counts as refused, and the draft returns to the box
- A send here does not leave attached images out: a shell command, /compact or the answer to a text question is refused while an image is attached
- A shell command leaves the staged chips and comments for the next message, also when it is refused
- The draft and its chips are keyed by the session key

State:
- Draft and staged chips live in the shared message box's stores under the session's draft key
- The refusal shown and the counts of attached video names, per mounted composer

Facts:
- A prompt sent into a running turn starts no `send` record: its first output waits for the step the model is in
- The `@` file list is loaded once per file scope when the composer mounts and stays empty when that read fails
- Uploads go under the draft key with its slashes replaced: a launcher's key holds the repository's path, and the backend refuses slashes in an upload's conversation
- Escape during a run is caught before the input sees it, unless a mode is open and the key does not come from a window
- While a text question is open, the next send is its answer and not a prompt; choice questions use the completion menu
- Only images and videos are accepted; a video is sent as an `@path` mention
- The terminal tool's status line (`agent-proc`) renders inside the box as a button that opens the terminal on this thread's processes
- A pasted video is stored in the session folder's `.pi/pastes/` and mentioned as `@<path>`; the user's Pi extension `video-paste.ts` turns the mention into frames

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/snap-view/ModeKeys.tsx`](../../components/ui/snap-view/ModeKeys.tsx.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/CompletionMenu.tsx`](../conversation/composer/CompletionMenu.tsx.md)
- [`src/frontend/features/conversation/composer/composerChips.ts`](../conversation/composer/composerChips.ts.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../editor/ShellTerminal.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](SessionInbox.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/pi/useSkillCommands.ts`](useSkillCommands.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiInsertion`](#interface-PiInsertion) | interface | ×6 | ×9 | Text or files put into the composer from outside, e.g. a quoted selection. | `src/frontend/features/pi/PiComposer.tsx:98-108` |
| [`Notice`](#interface-Notice) | interface | ×2 | ×9 |  | `src/frontend/features/pi/PiComposer.tsx:25-31` |
| [`PiComposer`](#interface-PiComposer) | function | ×2 | ×3 | Sends prompts, `!cmd`/`!!cmd` shell commands and `/compact` to a session. | `src/frontend/features/pi/PiComposer.tsx:187-389` |
| [`PiSubmit`](#interface-PiSubmit) | interface | ×2 | ×9 |  | `src/frontend/features/pi/PiComposer.tsx:53-59` |
| [`imageRefusal`](#interface-imageRefusal) | function | ×1 | ×1 | Why a send with images was refused; `what` names the command that has no place for them. | `src/frontend/features/pi/PiComposer.tsx:80-82` |
| [`imagesAmong`](#interface-imagesAmong) | function | ×1 | ×3 |  | `src/frontend/features/pi/PiComposer.tsx:75-77` |
| [`returnedMessage`](#interface-returnedMessage) | function | ×1 | ×1 | The insertion that puts a message that could not be sent back into a composer. | `src/frontend/features/pi/PiComposer.tsx:118-120` |
| [`takenBackMessage`](#interface-takenBackMessage) | function | ×1 | ×1 | The insertion that puts a message taken off the queue back into the composer. | `src/frontend/features/pi/PiComposer.tsx:123-125` |
| [`AttachedImage`](#interface-AttachedImage) | interface | ×0 | ×0 | An image block with the attachment it was read from. | `src/frontend/features/pi/PiComposer.tsx:49-51` |
| [`QueueMode`](#interface-QueueMode) | type | ×0 | ×0 | How a message sent while a run streams is queued: delivered after the current tool calls, or once the run ends. | `src/frontend/features/pi/PiComposer.tsx:34` |
| [`imageOf`](#interface-imageOf) | function | ×0 | ×0 |  | `src/frontend/features/pi/PiComposer.tsx:84-88` |

<a id="interface-PiInsertion"></a>

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:98-108` · interface · ×6 files · ×9 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside, e.g. a quoted selection.

<a id="interface-Notice"></a>

**`Notice`** · `src/frontend/features/pi/PiComposer.tsx:25-31` · interface · ×2 files · ×9 uses

```tsx
export interface Notice
```

<a id="interface-PiComposer"></a>

**`PiComposer`** · `src/frontend/features/pi/PiComposer.tsx:187-389` · function · ×2 files · ×3 uses

```tsx
export function PiComposer({ inputRef: ownerInputRef, sessionKey, files: fileScope, running, disabled, commands, areCommandsLoading = false, onType, dialog, pending, notices, statusLines, secretRequests, insertion = null, onInserted, leading, trailing, onSubmit, onEmptyEnter, onAbort, onAnswerDialog }: PiComposerProps)
```

Sends prompts, `!cmd`/`!!cmd` shell commands and `/compact` to a session.

- While a run streams Enter steers, Alt+Enter queues a follow-up, Esc aborts and takes queued messages back into the draft
- Ctrl+Enter sends a prompt and opens the inbox's next session in this tab once it is sent
- On an empty composer Ctrl+Enter only opens the next session, Alt+Enter the previous one
- `select` and `confirm` dialogs pick in the composer's menu, `input` and `editor` dialogs take the next send as their answer
- A send that has no place for its images is refused with a notice

<a id="interface-PiSubmit"></a>

**`PiSubmit`** · `src/frontend/features/pi/PiComposer.tsx:53-59` · interface · ×2 files · ×9 uses

```tsx
export interface PiSubmit
```

<a id="interface-imageRefusal"></a>

**`imageRefusal`** · `src/frontend/features/pi/PiComposer.tsx:80-82` · function · ×1 files · ×1 uses

```tsx
export function imageRefusal(what: string): string
```

Why a send with images was refused; `what` names the command that has no place for them.

<a id="interface-imagesAmong"></a>

**`imagesAmong`** · `src/frontend/features/pi/PiComposer.tsx:75-77` · function · ×1 files · ×3 uses

```tsx
export function imagesAmong(attachments: Attachment[]): Attachment[]
```

<a id="interface-returnedMessage"></a>

**`returnedMessage`** · `src/frontend/features/pi/PiComposer.tsx:118-120` · function · ×1 files · ×1 uses

```tsx
export function returnedMessage(action: ComposerAction, attachments: Attachment[]): PiInsertion
```

The insertion that puts a message that could not be sent back into a composer.

<a id="interface-takenBackMessage"></a>

**`takenBackMessage`** · `src/frontend/features/pi/PiComposer.tsx:123-125` · function · ×1 files · ×1 uses

```tsx
export function takenBackMessage(text: string, images: TakenBackMessage["images"]): PiInsertion
```

The insertion that puts a message taken off the queue back into the composer.

<a id="interface-AttachedImage"></a>

**`AttachedImage`** · `src/frontend/features/pi/PiComposer.tsx:49-51` · interface · ×0 files · ×0 uses

```tsx
export interface AttachedImage extends ImageContent
```

An image block with the attachment it was read from.

<a id="interface-QueueMode"></a>

**`QueueMode`** · `src/frontend/features/pi/PiComposer.tsx:34` · type · ×0 files · ×0 uses

```tsx
export type QueueMode
```

How a message sent while a run streams is queued: delivered after the current tool calls, or once the run ends.

<a id="interface-imageOf"></a>

**`imageOf`** · `src/frontend/features/pi/PiComposer.tsx:84-88` · function · ×0 files · ×0 uses

```tsx
export async function imageOf(attachment: Attachment): Promise<AttachedImage>
```
