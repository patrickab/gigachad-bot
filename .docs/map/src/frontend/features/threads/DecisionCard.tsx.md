# `src/frontend/features/threads/DecisionCard.tsx`

What a session's agent left to the user, one line each: pressing a line shows its answers, its bullet unfolds the…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../components/ui/Library.tsx.md)
- [`src/frontend/features/threads/BulletLine.tsx`](BulletLine.tsx.md)
- [`src/frontend/features/threads/decisionAnswers.ts`](decisionAnswers.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../mobile/thread/ThreadBriefing.tsx.md)
- [`src/frontend/features/pi/session-page/OpenDecisions.tsx`](../pi/session-page/OpenDecisions.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecisionCard`](#interface-DecisionCard) | function | ×2 | ×2 |  | `src/frontend/features/threads/DecisionCard.tsx:37-68` |
| [`OpenItems`](#interface-OpenItems) | function | ×2 | ×4 |  | `src/frontend/features/threads/DecisionCard.tsx:30-35` |

<a id="interface-DecisionCard"></a>

**`DecisionCard`** · `src/frontend/features/threads/DecisionCard.tsx:37-68` · function · ×2 files · ×2 uses

```tsx
export function DecisionCard({ decision, picked, onPick, onReject, error, link, touch = false }: DecisionCardProps)
```

<a id="interface-OpenItems"></a>

**`OpenItems`** · `src/frontend/features/threads/DecisionCard.tsx:30-35` · function · ×2 files · ×4 uses

```tsx
export function OpenItems({ children }: { children: ReactNode })
```
