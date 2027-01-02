# `src/frontend/features/threads/skillText.ts`

Separates what the user typed in a sent agent message from the skill text and notices the app added to it.

A message reaches the agent with text the user did not write: the whole instruction file of a called skill, and notices such as the output of `!` commands. Views use this to show only what was typed, and to keep the added parts when a message is edited or comes back to the message box.

Consumes:
- The `<skill name="...">` block the backend writes for a called skill (`thread_sends._expanded_skill`)
- The `<agent-notice parts="ids">` block of the backend's `thread_shell.with_context`, whose end tag repeats the ids

Provides:
- A sent message split into its skill block, its notices and the typed text
- The message as the user typed it, a loaded skill as `$name`
- An edited message that keeps the skill block and notices before the new text
- An unsent message for the message box with its notices last, as no other copy would reach the agent

Invariants:
- Both patterns must match the backend's formats; a block that does not match is shown as typed text
- The notice format is also read by the backend's `thread_shell.py` and by the session titles of `packages/harness-bridge/src/pi/catalogue.ts`: change all three together

Facts:
- Notices are taken out wherever they start a line, as the engine may join several messages, each with its own
- A skill block is recognised only at the start of what is left after the notices are taken out, and only one
- A skill body that itself contains a `</skill>` line followed by a blank line is cut there
- The `<agent-notice>` without `parts` that the backend appends for a pending merge is not matched here

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../pi/searchFocus.ts.md)
- [`src/frontend/features/threads/PendingMessages.tsx`](PendingMessages.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](useThread.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`splitPrompt`](#interface-splitPrompt) | function | ×3 | ×5 |  | `src/frontend/features/threads/skillText.ts:23-29` |
| [`typedPrompt`](#interface-typedPrompt) | function | ×3 | ×5 | A sent prompt as the user typed it, a loaded skill as `$name`. | `src/frontend/features/threads/skillText.ts:38-41` |
| [`SkillBlock`](#interface-SkillBlock) | interface | ×2 | ×2 |  | `src/frontend/features/threads/skillText.ts:4-9` |
| [`returnedPrompt`](#interface-returnedPrompt) | function | ×2 | ×3 | A message that comes back to the message box unsent: as typed, with its notices last, as no other copy would reach the… | `src/frontend/features/threads/skillText.ts:44-46` |
| [`editedPrompt`](#interface-editedPrompt) | function | ×1 | ×1 | `sent` with `text` in place of what the user typed. | `src/frontend/features/threads/skillText.ts:32-35` |

<a id="interface-splitPrompt"></a>

**`splitPrompt`** · `src/frontend/features/threads/skillText.ts:23-29` · function · ×3 files · ×5 uses

```ts
export function splitPrompt(sent: string): SplitPrompt
```

<a id="interface-typedPrompt"></a>

**`typedPrompt`** · `src/frontend/features/threads/skillText.ts:38-41` · function · ×3 files · ×5 uses

```ts
export function typedPrompt(sent: string): string
```

A sent prompt as the user typed it, a loaded skill as `$name`.

<a id="interface-SkillBlock"></a>

**`SkillBlock`** · `src/frontend/features/threads/skillText.ts:4-9` · interface · ×2 files · ×2 uses

```ts
export interface SkillBlock
```

<a id="interface-returnedPrompt"></a>

**`returnedPrompt`** · `src/frontend/features/threads/skillText.ts:44-46` · function · ×2 files · ×3 uses

```ts
export function returnedPrompt(sent: string): string
```

A message that comes back to the message box unsent: as typed, with its notices last, as no other copy would reach the agent.

<a id="interface-editedPrompt"></a>

**`editedPrompt`** · `src/frontend/features/threads/skillText.ts:32-35` · function · ×1 files · ×1 uses

```ts
export function editedPrompt(sent: string, text: string): string
```

`sent` with `text` in place of what the user typed.
