# `src/frontend/features/chat/useChatSkills.ts`

Offers the plain chat's skills as `$name` suggestions in the message box.

These are the plain chat's own skills, not the skill library of agent sessions.

Consumes:
- The backend's list of chat skills, names and descriptions

Provides:
- Completion of the draft, and the skills' command names as `skill:<name>`
- Nothing is offered until the list is read, or when reading it fails

Facts:
- Suggestions appear only while the whole draft is `$` followed by non-space characters
- The typed part is lowercased and matched anywhere in the skill's name, which is compared as it is

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/conversation/composer/CompletionMenu.tsx`](../conversation/composer/CompletionMenu.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](ChatContainer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useChatSkills`](#interface-useChatSkills) | function | ×1 | ×1 | Nothing until the skills are read, or when that fails. | `src/frontend/features/chat/useChatSkills.ts:11-25` |

<a id="interface-useChatSkills"></a>

**`useChatSkills`** · `src/frontend/features/chat/useChatSkills.ts:11-25` · function · ×1 files · ×1 uses

```ts
export function useChatSkills(): { complete: CompleteDraft; commandNames: readonly string[] }
```

Nothing until the skills are read, or when that fails.
