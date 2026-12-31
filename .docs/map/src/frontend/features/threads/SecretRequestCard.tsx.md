# `src/frontend/features/threads/SecretRequestCard.tsx`

The card in which a user answers or declines an agent's request for a secret such as a password or token.

Shown beside the desktop's message composer while an agent thread waits for a secret; the phone draws a card of its own. The user enters either the value or a reference to a password manager entry, which the backend resolves.

Consumes:
- One open secret request, and callbacks that answer or decline it and reject with the reason when refused

Provides:
- A refused answer shows its reason and leaves the request open for another try

Invariants:
- The secret is never displayed: the input is masked and cleared once the answer is accepted

Facts:
- The answer is trimmed before sending, so a literal secret loses spaces at its ends

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/ui/ElevatedContainer.tsx`](../../components/ui/ElevatedContainer.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/controlClasses.ts`](../../components/ui/controlClasses.ts.md)
- [`src/frontend/features/threads/PasskeyApproval.tsx`](PasskeyApproval.tsx.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SecretRequestCard`](#interface-SecretRequestCard) | function | ×1 | ×1 |  | `src/frontend/features/threads/SecretRequestCard.tsx:16-89` |

<a id="interface-SecretRequestCard"></a>

**`SecretRequestCard`** · `src/frontend/features/threads/SecretRequestCard.tsx:16-89` · function · ×1 files · ×1 uses

```tsx
export function SecretRequestCard({ request, onAnswer, onApprove, onDecline }: {
  request: OpenSecretRequest
  onAnswer: (answer: string) => Promise<void>
  onApprove: (approval: PasskeyApprovalAnswer) => Promise<void>
  onDecline: () => Promise<void>
})
```
