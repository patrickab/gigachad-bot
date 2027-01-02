# `src/frontend/features/chat/useChatChanges.ts`

Keeps an open chat current with other devices: reads it again once one of them wrote its file, never during a reply…

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../mobile/chat/useChatSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useChatChanges`](#interface-useChatChanges) | function | ×2 | ×2 | Call `catchUp` after another device changed the chat, once `isBusy` is over. One that rejects runs again after the next… | `src/frontend/features/chat/useChatChanges.ts:8-31` |

<a id="interface-useChatChanges"></a>

**`useChatChanges`** · `src/frontend/features/chat/useChatChanges.ts:8-31` · function · ×2 files · ×2 uses

```ts
export function useChatChanges({ historyFile, isBusy, catchUp }: {
  historyFile: string | null
  isBusy: boolean
  catchUp: () => Promise<void>
})
```

Call `catchUp` after another device changed the chat, once `isBusy` is over. One that rejects runs again after the next change or busy time.
