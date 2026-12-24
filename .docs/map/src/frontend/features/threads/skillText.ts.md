# `src/frontend/features/threads/skillText.ts`

The skill block a sent message opens with (`thread_sends._expanded_skill`), split off and shown as the call the user…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/threads/PendingMessages.tsx`](PendingMessages.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`typedPrompt`](#interface-typedPrompt) | function | ×3 | ×6 | A prompt as the user typed it: a skill it loaded as its call. | `src/frontend/features/threads/skillText.ts:20-23` |
| [`SkillBlock`](#interface-SkillBlock) | interface | ×1 | ×1 | A skill file a prompt loaded, as the harness expanded it at the prompt's start. | `src/frontend/features/threads/skillText.ts:4-9` |
| [`splitSkill`](#interface-splitSkill) | function | ×1 | ×2 | A prompt's text split into the skill block it opens with, if any, and the text after it. | `src/frontend/features/threads/skillText.ts:14-17` |

<a id="interface-typedPrompt"></a>

**`typedPrompt`** · `src/frontend/features/threads/skillText.ts:20-23` · function · ×3 files · ×6 uses

```ts
export function typedPrompt(sent: string): string
```

A prompt as the user typed it: a skill it loaded as its call.

<a id="interface-SkillBlock"></a>

**`SkillBlock`** · `src/frontend/features/threads/skillText.ts:4-9` · interface · ×1 files · ×1 uses

```ts
export interface SkillBlock
```

A skill file a prompt loaded, as the harness expanded it at the prompt's start.

<a id="interface-splitSkill"></a>

**`splitSkill`** · `src/frontend/features/threads/skillText.ts:14-17` · function · ×1 files · ×2 uses

```ts
export function splitSkill(text: string): { skill?: SkillBlock; text: string }
```

A prompt's text split into the skill block it opens with, if any, and the text after it.
