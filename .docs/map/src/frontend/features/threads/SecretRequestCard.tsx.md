# `src/frontend/features/threads/SecretRequestCard.tsx`

One open secret request of an agent thread, answered with a reference (contract thread-view, "Secret requests").

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/ui/ElevatedContainer.tsx`](../../components/ui/ElevatedContainer.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SecretRequestCard`](#interface-SecretRequestCard) | function | ×1 | ×1 |  | `src/frontend/features/threads/SecretRequestCard.tsx:18-76` |

<a id="interface-SecretRequestCard"></a>

**`SecretRequestCard`** · `src/frontend/features/threads/SecretRequestCard.tsx:18-76` · function · ×1 files · ×1 uses

```tsx
export function SecretRequestCard({ request, onAnswer, onDecline }: {
  request: OpenSecretRequest
  onAnswer: (answer: string) => Promise<void>
  onDecline: () => Promise<void>
})
```
