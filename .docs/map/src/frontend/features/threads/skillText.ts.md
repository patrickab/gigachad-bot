# `src/frontend/features/threads/skillText.ts`

Recognises the skill text a sent message starts with and shows it as the short `/skill:` call the user typed.

When a user calls a skill (a reusable instruction file), the message is sent with the skill's whole text in front. Views use this to show the short call instead of that text, and to keep the original block when a message is edited and sent again.

Consumes:
- The `<skill name="...">` block format written by the backend (`thread_sends._expanded_skill`)

Provides:
- A message split into its skill block, if any, and the text after it
- The message as the user typed it

Invariants:
- The pattern must match the backend's block format; a message that does not match is shown in full, skill text included

Facts:
- Only a block at the very start of a message is recognised, and only one
- A skill body that itself contains a `</skill>` line followed by a blank line is cut there

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../pi/searchFocus.ts.md)
- [`src/frontend/features/threads/PendingMessages.tsx`](PendingMessages.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`typedPrompt`](#interface-typedPrompt) | function | ×3 | ×5 | A prompt as the user typed it: a skill it loaded as its call. | `src/frontend/features/threads/skillText.ts:20-23` |
| [`splitSkill`](#interface-splitSkill) | function | ×2 | ×3 | A prompt's text split into the skill block it opens with, if any, and the text after it. | `src/frontend/features/threads/skillText.ts:14-17` |
| [`SkillBlock`](#interface-SkillBlock) | interface | ×1 | ×1 | A skill file a prompt loaded, as the harness expanded it at the prompt's start. | `src/frontend/features/threads/skillText.ts:4-9` |

<a id="interface-typedPrompt"></a>

**`typedPrompt`** · `src/frontend/features/threads/skillText.ts:20-23` · function · ×3 files · ×5 uses

```ts
export function typedPrompt(sent: string): string
```

A prompt as the user typed it: a skill it loaded as its call.

<a id="interface-splitSkill"></a>

**`splitSkill`** · `src/frontend/features/threads/skillText.ts:14-17` · function · ×2 files · ×3 uses

```ts
export function splitSkill(text: string): { skill?: SkillBlock; text: string }
```

A prompt's text split into the skill block it opens with, if any, and the text after it.

<a id="interface-SkillBlock"></a>

**`SkillBlock`** · `src/frontend/features/threads/skillText.ts:4-9` · interface · ×1 files · ×1 uses

```ts
export interface SkillBlock
```

A skill file a prompt loaded, as the harness expanded it at the prompt's start.
