# `src/frontend/features/chat/ContextUsage.tsx`

Shows in the top bar how much of the model's context window the chat's last turn used.

Consumes:
- The chat's usage and the model catalogue's context window for the selected model

Provides:
- The chat's context readout

Facts:
- After a tool turn, except one with a mind map, the readout is too high: the backend reports the sum of both model rounds, each counting the whole prompt
- The tone follows absolute tokens, not the share: long contexts get slow, costly and forgetful whatever the window
- Only the token count shows when the model's window is unknown, and nothing before the first turn

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatContextUsage`](#interface-ChatContextUsage) | function | ×1 | ×1 | A chat's readout, `12.3k \| 1%`: the last turn's tokens against the selected model's context window, tokens only when it… | `src/frontend/features/chat/ContextUsage.tsx:13-32` |

<a id="interface-ChatContextUsage"></a>

**`ChatContextUsage`** · `src/frontend/features/chat/ContextUsage.tsx:13-32` · function · ×1 files · ×1 uses

```tsx
export function ChatContextUsage({ chat, model }: { chat: ChatStore; model: string })
```

A chat's readout, `12.3k | 1%`: the last turn's tokens against the selected model's context window, tokens only when it is unknown. Hidden before the first turn. Styled like the model chip's label.
