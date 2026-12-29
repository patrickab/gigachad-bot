# `src/frontend/features/sign-in/SignInControl.tsx`

Shows whether a service is signed in and offers sign-in and sign-out, given only the login's id.

Consumes:
- The shared list of logins of the id's kind
- The sign-in dialog, which runs the sign-in itself
- The backend's sign-out call

Provides:
- A full control with state, sign in or again, confirmed sign-out and the login's note
- A sign-in button alone and a state dot
- An id that is not listed renders nothing; while the list cannot be read, the read error shows instead

Facts:
- The button alone stops click propagation: React bubbles the dialog's presses to a surrounding row that may act on them
- After signing out this file refreshes the list; after a sign-in it closes the dialog and calls `onChanged` without refreshing

## Directory

- [`src/frontend/features/sign-in/`](../sign-in.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](SignInDialog.tsx.md)
- [`src/frontend/features/sign-in/loginsResource.ts`](loginsResource.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/pi/AgentPicker.tsx`](../pi/AgentPicker.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/store/LibraryDetail.tsx`](../store/LibraryDetail.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SignInButton`](#interface-SignInButton) | function | ×3 | ×3 | The sign-in button alone, in the text size around it. An unknown id renders nothing. | `src/frontend/features/sign-in/SignInControl.tsx:53-61` |
| [`SignInControl`](#interface-SignInControl) | function | ×2 | ×2 | State of the login with sign in, sign in again and sign out. An unknown id renders nothing. | `src/frontend/features/sign-in/SignInControl.tsx:64-86` |
| [`LoginStateDot`](#interface-LoginStateDot) | function | ×1 | ×1 |  | `src/frontend/features/sign-in/SignInControl.tsx:24-27` |

<a id="interface-SignInButton"></a>

**`SignInButton`** · `src/frontend/features/sign-in/SignInControl.tsx:53-61` · function · ×3 files · ×3 uses

```tsx
export function SignInButton({ login: loginId, onChanged }: { login: string; onChanged?: () => void })
```

The sign-in button alone, in the text size around it. An unknown id renders nothing.

<a id="interface-SignInControl"></a>

**`SignInControl`** · `src/frontend/features/sign-in/SignInControl.tsx:64-86` · function · ×2 files · ×2 uses

```tsx
export function SignInControl({ login: loginId, onChanged }: { login: string; onChanged?: () => void })
```

State of the login with sign in, sign in again and sign out. An unknown id renders nothing.

<a id="interface-LoginStateDot"></a>

**`LoginStateDot`** · `src/frontend/features/sign-in/SignInControl.tsx:24-27` · function · ×1 files · ×1 uses

```tsx
export function LoginStateDot({ state }: { state: Login["state"] })
```
