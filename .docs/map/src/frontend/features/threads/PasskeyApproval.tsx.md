# `src/frontend/features/threads/PasskeyApproval.tsx`

What the user answers when an agent wants to use the passkey of a site or to register one of its own there.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadRequests.tsx`](../mobile/thread/ThreadRequests.tsx.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](SecretRequestCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PasskeyApproval`](#interface-PasskeyApproval) | function | ×2 | ×2 |  | `src/frontend/features/threads/PasskeyApproval.tsx:19-47` |
| [`isPasskeyRequest`](#interface-isPasskeyRequest) | constant | ×2 | ×2 |  | `src/frontend/features/threads/PasskeyApproval.tsx:14` |
| [`passkeyRequestTitle`](#interface-passkeyRequestTitle) | constant | ×2 | ×2 |  | `src/frontend/features/threads/PasskeyApproval.tsx:16-17` |

<a id="interface-PasskeyApproval"></a>

**`PasskeyApproval`** · `src/frontend/features/threads/PasskeyApproval.tsx:19-47` · function · ×2 files · ×2 uses

```tsx
export function PasskeyApproval({ request, isBusy, onApprove, onDecline, primaryClassName, quietClassName }: {
  request: OpenSecretRequest
  isBusy: boolean
  onApprove: (approval: PasskeyApprovalAnswer) => void
  onDecline: () => void
  primaryClassName: string
  quietClassName: string
})
```

<a id="interface-isPasskeyRequest"></a>

**`isPasskeyRequest`** · `src/frontend/features/threads/PasskeyApproval.tsx:14` · constant · ×2 files · ×2 uses

```tsx
export const isPasskeyRequest
```

<a id="interface-passkeyRequestTitle"></a>

**`passkeyRequestTitle`** · `src/frontend/features/threads/PasskeyApproval.tsx:16-17` · constant · ×2 files · ×2 uses

```tsx
export const passkeyRequestTitle
```
