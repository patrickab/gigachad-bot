# `src/frontend/features/chat/ContextUsage.tsx`

?

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/components/ui/TopBarFit.tsx`](../../components/ui/TopBarFit.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../../lib/backend/resources.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatContextUsage`](#interface-ChatContextUsage) | function | ×1 | ×1 | A chat's readout, `12.3k \| 1%`: the last turn's tokens against the selected model's context window, tokens only when it… | `src/frontend/features/chat/ContextUsage.tsx:22-41` |
| [`compactTokens`](#interface-compactTokens) | function | ×1 | ×2 |  | `src/frontend/features/chat/ContextUsage.tsx:11-13` |
| [`contextTone`](#interface-contextTone) | function | ×1 | ×1 | Context readout tone, by tokens not share: long contexts get slow, costly and forgetful whatever the window. Bold past… | `src/frontend/features/chat/ContextUsage.tsx:16-19` |

<a id="interface-ChatContextUsage"></a>

**`ChatContextUsage`** · `src/frontend/features/chat/ContextUsage.tsx:22-41` · function · ×1 files · ×1 uses

```tsx
export function ChatContextUsage({ chat, model }: { chat: ChatStore; model: string })
```

A chat's readout, `12.3k | 1%`: the last turn's tokens against the selected model's context window, tokens only when it is unknown. Hidden before the first turn. Styled like the model chip's label.

<a id="interface-compactTokens"></a>

**`compactTokens`** · `src/frontend/features/chat/ContextUsage.tsx:11-13` · function · ×1 files · ×2 uses

```tsx
export function compactTokens(tokens: number): string
```

<a id="interface-contextTone"></a>

**`contextTone`** · `src/frontend/features/chat/ContextUsage.tsx:16-19` · function · ×1 files · ×1 uses

```tsx
export function contextTone(tokens: number | null): string
```

Context readout tone, by tokens not share: long contexts get slow, costly and forgetful whatever the window. Bold past 200k, yellow past 400k.
