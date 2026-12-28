# `src/frontend/features/chat/useChatSkills.ts`

The plain chat's own skills as the composer's `$<name>` suggestions, not the skill library of agent sessions.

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
