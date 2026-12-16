# `src/frontend/features/chat/useChatTurns.ts`

?

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/chat/EnabledToolsContext.tsx`](EnabledToolsContext.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](attachments.ts.md)
- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/references.ts`](../../lib/backend/references.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useChatTurns`](#interface-useChatTurns) | function | ×1 | ×1 | Send and edit chat turns: attachment intake, tool artifacts, autosave, pair delete and edit, and undoable attachment… | `src/frontend/features/chat/useChatTurns.ts:65-255` |
| [`DELETE_UNSAVED`](#interface-DELETE_UNSAVED) | constant | ×0 | ×0 | What the reader is told when a pair's delete or an edit's cut could not be saved: the pair stays. | `src/frontend/features/chat/useChatTurns.ts:56` |
| [`EDIT_UNSAVED`](#interface-EDIT_UNSAVED) | constant | ×0 | ×0 |  | `src/frontend/features/chat/useChatTurns.ts:57` |

<a id="interface-useChatTurns"></a>

**`useChatTurns`** · `src/frontend/features/chat/useChatTurns.ts:65-255` · function · ×1 files · ×1 uses

```ts
export function useChatTurns({
  chat,
  chatId,
  projectSlug,
  config,
  reasoningEffort,
  prompts,
  save,
  autosave,
}: {
  chat: ChatStore
  chatId: string
  projectSlug: string | null
  config: TabConfig
  reasoningEffort: string
  prompts: Record<string, string>
  save: (messages: Message[], usage: Usage) => Promise<void>
  autosave: (messages: Message[], usage: Usage) => Promise<void>
})
```

Send and edit chat turns: attachment intake, tool artifacts, autosave, pair delete and edit, and undoable attachment removal.

- `save` writes the history file (a no-op without one) and rejects when it fails; `autosave` swallows that
- `turnError`: why the last delete or edit left its pair in place, null once a later one (or a send) goes through

<a id="interface-DELETE_UNSAVED"></a>

**`DELETE_UNSAVED`** · `src/frontend/features/chat/useChatTurns.ts:56` · constant · ×0 files · ×0 uses

```ts
export const DELETE_UNSAVED
```

What the reader is told when a pair's delete or an edit's cut could not be saved: the pair stays.

<a id="interface-EDIT_UNSAVED"></a>

**`EDIT_UNSAVED`** · `src/frontend/features/chat/useChatTurns.ts:57` · constant · ×0 files · ×0 uses

```ts
export const EDIT_UNSAVED
```
