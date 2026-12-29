# `src/frontend/features/sign-in`

The shared sign-in: shows whether something is signed in, and the dialog that signs in to any service.

One flow for everything that needs a login, such as the model providers of the coding agent Pi or the connectors (outside tool servers) an agent uses; what exists to sign in to comes from the backend, so nothing here names a service. The model settings use it, and so do the desktop and phone views that show what does not work with an agent. A caller holds only a login's id: the control shows the login's state and opens the dialog, or the caller opens the dialog itself. The dialog starts a flow in the backend and asks about once a second what to show or ask, until the flow has ended; closing it cancels the flow. The logins of a kind are held once for all views and read again on each mount and after every change made here.

## Boundaries

- Names no login kind and no caller
- `features/settings`, `features/navigation`, `features/pi` and `features/mobile` may import it

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`SignInControl.tsx`](sign-in/SignInControl.tsx.md) | Shows whether something is signed in and signs in, again and out; callers hand it only the login's id. |
| [`SignInDialog.tsx`](sign-in/SignInDialog.tsx.md)   | The shared sign-in dialog: shows what a running sign-in asks or reports, for any service. |
| [`loginsResource.ts`](sign-in/loginsResource.ts.md) | The logins all views share, one resource per kind. No event announces a change: whoever signs in or out refreshes the… |
| [`useSignInFlow.ts`](sign-in/useSignInFlow.ts.md)   | Runs one sign-in from start to end by asking the backend about once a second. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/features/mobile/new/`](mobile/new.md)
- [`src/frontend/features/mobile/thread/`](mobile/thread.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/settings/`](settings.md)
- [`src/frontend/features/store/`](store.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SignInButton`](sign-in/SignInControl.tsx.md#interface-SignInButton) | function | ×3 | ×3 | The sign-in button alone, in the text size around it. An unknown id renders nothing. | `src/frontend/features/sign-in/SignInControl.tsx:53-61` |
| [`SignInControl`](sign-in/SignInControl.tsx.md#interface-SignInControl) | function | ×2 | ×2 | State of the login with sign in, sign in again and sign out. An unknown id renders nothing. | `src/frontend/features/sign-in/SignInControl.tsx:64-86` |
| [`SignInDialog`](sign-in/SignInDialog.tsx.md#interface-SignInDialog) | function | ×2 | ×2 |  | `src/frontend/features/sign-in/SignInDialog.tsx:130-159` |
| [`LoginStateDot`](sign-in/SignInControl.tsx.md#interface-LoginStateDot) | function | ×1 | ×1 |  | `src/frontend/features/sign-in/SignInControl.tsx:24-27` |
| [`loginsResource`](sign-in/loginsResource.ts.md#interface-loginsResource) | constant | ×1 | ×1 |  | `src/frontend/features/sign-in/loginsResource.ts:4` |

**`SignInButton`** · `src/frontend/features/sign-in/SignInControl.tsx:53-61` · function · ×3 files · ×3 uses

```tsx
export function SignInButton({ login: loginId, onChanged }: { login: string; onChanged?: () => void })
```

The sign-in button alone, in the text size around it. An unknown id renders nothing.

**`SignInControl`** · `src/frontend/features/sign-in/SignInControl.tsx:64-86` · function · ×2 files · ×2 uses

```tsx
export function SignInControl({ login: loginId, onChanged }: { login: string; onChanged?: () => void })
```

State of the login with sign in, sign in again and sign out. An unknown id renders nothing.

**`SignInDialog`** · `src/frontend/features/sign-in/SignInDialog.tsx:130-159` · function · ×2 files · ×2 uses

```tsx
export function SignInDialog({ login: loginId, onClose, onDone }: {
  login: string
  /** Closing cancels a running flow. */
  onClose: () => void
  /** The login is stored. Also fires after `onClose` when the flow was done before the cancel reached it. */
  onDone: () => void
})
```

**`LoginStateDot`** · `src/frontend/features/sign-in/SignInControl.tsx:24-27` · function · ×1 files · ×1 uses

```tsx
export function LoginStateDot({ state }: { state: Login["state"] })
```

**`loginsResource`** · `src/frontend/features/sign-in/loginsResource.ts:4` · constant · ×1 files · ×1 uses

```ts
export const loginsResource
```
