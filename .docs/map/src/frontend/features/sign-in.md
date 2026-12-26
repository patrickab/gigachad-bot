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
| [`SignInControl.tsx`](sign-in/SignInControl.tsx.md) | Whether something is signed in, with signing in, again and out (contract sign-in). It holds nothing but the login's id.… |
| [`SignInDialog.tsx`](sign-in/SignInDialog.tsx.md)   | The shared sign-in dialog: shows what a running sign-in asks or reports, for any service. |
| [`loginsResource.ts`](sign-in/loginsResource.ts.md) | The logins as every view shares them, one resource per kind. No event announces a change: views read again as they… |
| [`useSignInFlow.ts`](sign-in/useSignInFlow.ts.md)   | Runs one sign-in from start to end by asking the backend about once a second. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)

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
| [`SignInControl`](sign-in/SignInControl.tsx.md#interface-SignInControl) | function | ×5 | ×5 | Shows whether `login` is signed in, with sign in, sign in again and sign out, and opens the shared dialog. An id no… | `src/frontend/features/sign-in/SignInControl.tsx:35-80` |
| [`SignInDialog`](sign-in/SignInDialog.tsx.md#interface-SignInDialog) | function | ×2 | ×2 | The shared sign-in dialog for `login`, open while mounted. | `src/frontend/features/sign-in/SignInDialog.tsx:155-183` |
| [`LoginStateDot`](sign-in/SignInControl.tsx.md#interface-LoginStateDot) | function | ×1 | ×1 | The state of a login as a dot, named for screen readers only: for a row that has no room for `SignInControl`. | `src/frontend/features/sign-in/SignInControl.tsx:26-29` |
| [`loginsResource`](sign-in/loginsResource.ts.md#interface-loginsResource) | constant | ×1 | ×1 |  | `src/frontend/features/sign-in/loginsResource.ts:5` |

**`SignInControl`** · `src/frontend/features/sign-in/SignInControl.tsx:35-80` · function · ×5 files · ×5 uses

```tsx
export function SignInControl({ login: loginId, compact = false, onChanged }: { login: string; compact?: boolean; onChanged?: () => void })
```

Shows whether `login` is signed in, with sign in, sign in again and sign out, and opens the shared dialog. An id no kind lists renders nothing.
`compact` is the sign-in button alone, in the text size around it.

**`SignInDialog`** · `src/frontend/features/sign-in/SignInDialog.tsx:155-183` · function · ×2 files · ×2 uses

```tsx
export function SignInDialog({ login: loginId, onClose, onDone }: {
  login: string
  /** Closed before the sign-in succeeded; a running flow is cancelled. */
  onClose: () => void
  /** The login is stored. Also fires after `onClose`, when the flow was done before the cancel reached it. */
  onDone: () => void
})
```

The shared sign-in dialog for `login`, open while mounted.

**`LoginStateDot`** · `src/frontend/features/sign-in/SignInControl.tsx:26-29` · function · ×1 files · ×1 uses

```tsx
export function LoginStateDot({ state }: { state: Login["state"] })
```

The state of a login as a dot, named for screen readers only: for a row that has no room for `SignInControl`.

**`loginsResource`** · `src/frontend/features/sign-in/loginsResource.ts:5` · constant · ×1 files · ×1 uses

```ts
export const loginsResource
```
