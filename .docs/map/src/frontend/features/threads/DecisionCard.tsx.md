# `src/frontend/features/threads/DecisionCard.tsx`

A decision a session's agent left to the user: its question, what to know, the options to pick from and the folded…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../components/ui/Library.tsx.md)
- [`src/frontend/features/threads/decisionAnswers.ts`](decisionAnswers.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../mobile/thread/ThreadBriefing.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../pi/session-page/SessionOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecisionCard`](#interface-DecisionCard) | function | ×2 | ×2 |  | `src/frontend/features/threads/DecisionCard.tsx:29-54` |

<a id="interface-DecisionCard"></a>

**`DecisionCard`** · `src/frontend/features/threads/DecisionCard.tsx:29-54` · function · ×2 files · ×2 uses

```tsx
export function DecisionCard({ decision, isPicked, onPick, onReject, error, link, touch = false }: DecisionCardProps)
```
