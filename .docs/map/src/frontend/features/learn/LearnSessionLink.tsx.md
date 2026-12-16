# `src/frontend/features/learn/LearnSessionLink.tsx`

?

## Directory

- [`src/frontend/features/learn/`](../learn.md)

## Imports

- [`src/frontend/features/learn/LearnProvider.tsx`](LearnProvider.tsx.md)
- [`src/frontend/features/learn/items.ts`](items.ts.md)

## Imported by

- [`src/frontend/features/chat/toolRenderers.tsx`](../chat/toolRenderers.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnSessionLink`](#interface-LearnSessionLink) | function | ×1 | ×1 | A link that shows learn session `sessionId` in a new tab, as a session of project `projectSlug` (null: none). | `src/frontend/features/learn/LearnSessionLink.tsx:8-30` |

<a id="interface-LearnSessionLink"></a>

**`LearnSessionLink`** · `src/frontend/features/learn/LearnSessionLink.tsx:8-30` · function · ×1 files · ×1 uses

```tsx
export function LearnSessionLink({ sessionId, title, projectSlug }: { sessionId: string; title: string; projectSlug: string | null })
```

A link that shows learn session `sessionId` in a new tab, as a session of project `projectSlug` (null: none).
