# `src/frontend/app/_components/useTabChat.ts`

One tab's chat: history, turns, attachments and shortcuts, run in every mode so the chat survives mode switches.

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/components/ui/ArchitectureIcon.tsx`](../../components/ui/ArchitectureIcon.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](../../features/chat/attachments.ts.md)
- [`src/frontend/features/chat/chatStore.ts`](../../features/chat/chatStore.ts.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](../../features/chat/composer/ChatInput.tsx.md)
- [`src/frontend/features/chat/useChatConfig.ts`](../../features/chat/useChatConfig.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../../features/chat/useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../../features/settings/ReasoningSelector.tsx.md)
- [`src/frontend/hooks/useBusyCount.ts`](../../hooks/useBusyCount.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](TabContent.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTabChat`](#interface-useTabChat) | function | ×1 | ×1 | Run one tab's chat (history, turns, attachments, shortcuts); called in every mode so the chat survives mode switches. | `src/frontend/app/_components/useTabChat.ts:26-156` |

<a id="interface-useTabChat"></a>

**`useTabChat`** · `src/frontend/app/_components/useTabChat.ts:26-156` · function · ×1 files · ×1 uses

```ts
export function useTabChat({ onOpenChat, onOpenItem }: { onOpenChat: (historyFile: string) => void; onOpenItem: (item: WorkspaceItem) => void })
```

Run one tab's chat (history, turns, attachments, shortcuts); called in every mode so the chat survives mode switches.
