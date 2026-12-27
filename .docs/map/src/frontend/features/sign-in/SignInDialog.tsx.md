# `src/frontend/features/sign-in/SignInDialog.tsx`

The shared sign-in dialog: shows what a running sign-in asks or reports, for any service.

Opened by the sign-in control or by a caller with a trigger of its own. It knows no service: the ways to sign in come from the login, everything else from the flow the backend runs.

Consumes:
- The logins of the login's kind, for its label and methods
- The flow followed by `useSignInFlow`

Provides:
- Starts at once when the login offers one method, else asks for the method
- `onDone` fires once the login is stored, also after `onClose` when the flow was done before the cancel reached it

Invariants:
- An answer lives only in its field's state, which goes away with the question once it is sent
- Only http and https addresses become links

Facts:
- Drawn as a manual popover in the body: the model picker's panel lies in the browser's top layer, above every z-index
- Mouse presses inside are stopped, since popovers around the caller close on a press outside them; clicks are not stopped, the desktop app opens external links from a click listener on the document
- A `text` question may be answered empty, a secret or pasted address not

## Directory

- [`src/frontend/features/sign-in/`](../sign-in.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/sign-in/loginsResource.ts`](loginsResource.ts.md)
- [`src/frontend/features/sign-in/useSignInFlow.ts`](useSignInFlow.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/copyText.ts`](../../lib/copyText.ts.md)

## Imported by

- [`src/frontend/features/navigation/ClaudeAccounts.tsx`](../navigation/ClaudeAccounts.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](SignInControl.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SignInDialog`](#interface-SignInDialog) | function | ×3 | ×3 | The shared sign-in dialog for `login`, open while mounted. | `src/frontend/features/sign-in/SignInDialog.tsx:132-160` |

<a id="interface-SignInDialog"></a>

**`SignInDialog`** · `src/frontend/features/sign-in/SignInDialog.tsx:132-160` · function · ×3 files · ×3 uses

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
