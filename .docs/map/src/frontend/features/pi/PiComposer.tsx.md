# `src/frontend/features/pi/PiComposer.tsx`

The message box of agent threads: sends prompts, shell commands and attachments, and answers the agent's questions.

It adapts the message box that chats and agent threads share to a running coding agent. While the agent works, a message can steer the current run or wait as a follow-up, and Escape stops the run. Questions the agent asks are answered in the same box, and queued messages, notices and extension status lines sit above it.

Consumes:
- The shared message box (`features/conversation/composer`) with its draft, chips, completion menu and attachment handling
- The files of the repository or session folder for `@` completion, and the agent's commands plus the user's skills for `/` and `$`
- The waiting passage comments of the draft, which join a prompt
- Upload of pasted videos into the session folder, which returns the path to mention

Provides:
- One submit per send: the action, its images with the attachments they came from, and how it queues during a run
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
- Escape during a run is caught before the input sees it
- While a text question is open, the next send is its answer and not a prompt; choice questions use the completion menu
- Only images and videos are accepted; a video is sent as an `@path` mention
- The terminal tool's status line (`agent-proc`) renders inside the box as a button that opens the terminal on this thread's processes
- A pasted video is stored in the session folder's `.pi/pastes/` and mentioned as `@<path>`; the user's Pi extension `video-paste.ts` turns the mention into frames

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/passages/commentStore.ts`](../../components/content/passages/commentStore.ts.md)
- [`src/frontend/components/content/passages/passage.ts`](../../components/content/passages/passage.ts.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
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
| [`PiInsertion`](#interface-PiInsertion) | interface | ×6 | ×9 | Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from… | `src/frontend/features/pi/PiComposer.tsx:117-123` |
| [`Notice`](#interface-Notice) | interface | ×2 | ×8 |  | `src/frontend/features/pi/PiComposer.tsx:32-38` |
| [`PiComposer`](#interface-PiComposer) | function | ×2 | ×3 |  | `src/frontend/features/pi/PiComposer.tsx:212-413` |
| [`PiSubmit`](#interface-PiSubmit) | interface | ×2 | ×9 | One composer send: what it does, its images, and how it queues while a run streams (Ctrl+Enter steers, Alt+Enter… | `src/frontend/features/pi/PiComposer.tsx:57-63` |
| [`PiSubmitResult`](#interface-PiSubmitResult) | type | ×1 | ×3 | Whether a submit went out; `withoutComments`: it did as `textWithoutComments`, so the comments keep waiting. | `src/frontend/features/pi/PiComposer.tsx:66` |
| [`imageRefusal`](#interface-imageRefusal) | function | ×1 | ×1 | Why a send with images was refused; `what` names the command that has no place for them. | `src/frontend/features/pi/PiComposer.tsx:87-89` |
| [`imagesAmong`](#interface-imagesAmong) | function | ×1 | ×3 |  | `src/frontend/features/pi/PiComposer.tsx:82-84` |
| [`returnedMessage`](#interface-returnedMessage) | function | ×1 | ×1 | A message that could not be sent, as the insertion that puts it back into a composer: its text and its images as chips. | `src/frontend/features/pi/PiComposer.tsx:133-135` |
| [`takenBackMessage`](#interface-takenBackMessage) | function | ×1 | ×1 | A waiting message taken off the queue to be changed, as the insertion that puts it into the composer; `text` as the… | `src/frontend/features/pi/PiComposer.tsx:138-144` |
| [`AttachedImage`](#interface-AttachedImage) | interface | ×0 | ×0 | An image block with the attachment it was read from, which shows it as a composer chip again when its message fails. | `src/frontend/features/pi/PiComposer.tsx:52-54` |
| [`QueueMode`](#interface-QueueMode) | type | ×0 | ×0 | How a message sent while a run streams is queued: delivered after the current tool calls, or once the run ends (F4). | `src/frontend/features/pi/PiComposer.tsx:41` |
| [`imageOf`](#interface-imageOf) | function | ×0 | ×0 | `attachment` (an image) as a Pi image block. | `src/frontend/features/pi/PiComposer.tsx:92-101` |

<a id="interface-PiInsertion"></a>

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:117-123` · interface · ×6 files · ×9 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from the next.

- `text` with a `label` is staged as a composer chip, without one it is appended to the draft
- `files` are attached like pasted files, images go to Pi as image blocks, videos are mentioned like pasted ones
- `attachments` are stored already and become chips as they are

<a id="interface-Notice"></a>

**`Notice`** · `src/frontend/features/pi/PiComposer.tsx:32-38` · interface · ×2 files · ×8 uses

```tsx
export interface Notice
```

<a id="interface-PiComposer"></a>

**`PiComposer`** · `src/frontend/features/pi/PiComposer.tsx:212-413` · function · ×2 files · ×3 uses

```tsx
export function PiComposer({ inputRef: ownerInputRef, sessionKey, files: fileScope, running, disabled, commands, areCommandsLoading = false, onType, dialog, pending, notices, statusLines, editorText, secretRequests, insertion = null, onInserted, leading, trailing, onSubmit, onAbort, onAnswerDialog }: PiComposerProps)
```

<a id="interface-PiSubmit"></a>

**`PiSubmit`** · `src/frontend/features/pi/PiComposer.tsx:57-63` · interface · ×2 files · ×9 uses

```tsx
export interface PiSubmit
```

One composer send: what it does, its images, and how it queues while a run streams (Ctrl+Enter steers, Alt+Enter follows up).

<a id="interface-PiSubmitResult"></a>

**`PiSubmitResult`** · `src/frontend/features/pi/PiComposer.tsx:66` · type · ×1 files · ×3 uses

```tsx
export type PiSubmitResult
```

Whether a submit went out; `withoutComments`: it did as `textWithoutComments`, so the comments keep waiting.

<a id="interface-imageRefusal"></a>

**`imageRefusal`** · `src/frontend/features/pi/PiComposer.tsx:87-89` · function · ×1 files · ×1 uses

```tsx
export function imageRefusal(what: string): string
```

Why a send with images was refused; `what` names the command that has no place for them.

<a id="interface-imagesAmong"></a>

**`imagesAmong`** · `src/frontend/features/pi/PiComposer.tsx:82-84` · function · ×1 files · ×3 uses

```tsx
export function imagesAmong(attachments: Attachment[]): Attachment[]
```

<a id="interface-returnedMessage"></a>

**`returnedMessage`** · `src/frontend/features/pi/PiComposer.tsx:133-135` · function · ×1 files · ×1 uses

```tsx
export function returnedMessage(action: ComposerAction, attachments: Attachment[]): PiInsertion
```

A message that could not be sent, as the insertion that puts it back into a composer: its text and its images as chips.

<a id="interface-takenBackMessage"></a>

**`takenBackMessage`** · `src/frontend/features/pi/PiComposer.tsx:138-144` · function · ×1 files · ×1 uses

```tsx
export function takenBackMessage(text: string, images: TakenBackMessage["images"]): PiInsertion
```

A waiting message taken off the queue to be changed, as the insertion that puts it into the composer; `text` as the user typed it.

<a id="interface-AttachedImage"></a>

**`AttachedImage`** · `src/frontend/features/pi/PiComposer.tsx:52-54` · interface · ×0 files · ×0 uses

```tsx
export interface AttachedImage extends ImageContent
```

An image block with the attachment it was read from, which shows it as a composer chip again when its message fails.

<a id="interface-QueueMode"></a>

**`QueueMode`** · `src/frontend/features/pi/PiComposer.tsx:41` · type · ×0 files · ×0 uses

```tsx
export type QueueMode
```

How a message sent while a run streams is queued: delivered after the current tool calls, or once the run ends (F4).

<a id="interface-imageOf"></a>

**`imageOf`** · `src/frontend/features/pi/PiComposer.tsx:92-101` · function · ×0 files · ×0 uses

```tsx
export async function imageOf(attachment: Attachment): Promise<AttachedImage>
```

`attachment` (an image) as a Pi image block.
