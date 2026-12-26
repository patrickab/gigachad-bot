# `src/frontend/features/sign-in/SignInControl.tsx`

Whether something is signed in, with signing in, again and out (contract sign-in). It holds nothing but the login's id.…

## Directory

- [`src/frontend/features/sign-in/`](../sign-in.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](SignInDialog.tsx.md)
- [`src/frontend/features/sign-in/loginsResource.ts`](loginsResource.ts.md)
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
| [`SignInControl`](#interface-SignInControl) | function | ×5 | ×5 | Shows whether `login` is signed in, with sign in, sign in again and sign out, and opens the shared dialog. An id no… | `src/frontend/features/sign-in/SignInControl.tsx:35-80` |
| [`LoginStateDot`](#interface-LoginStateDot) | function | ×1 | ×1 | The state of a login as a dot, named for screen readers only: for a row that has no room for `SignInControl`. | `src/frontend/features/sign-in/SignInControl.tsx:26-29` |

<a id="interface-SignInControl"></a>

**`SignInControl`** · `src/frontend/features/sign-in/SignInControl.tsx:35-80` · function · ×5 files · ×5 uses

```tsx
export function SignInControl({ login: loginId, compact = false, onChanged }: { login: string; compact?: boolean; onChanged?: () => void })
```

Shows whether `login` is signed in, with sign in, sign in again and sign out, and opens the shared dialog. An id no kind lists renders nothing.
`compact` is the sign-in button alone, in the text size around it.

<a id="interface-LoginStateDot"></a>

**`LoginStateDot`** · `src/frontend/features/sign-in/SignInControl.tsx:26-29` · function · ×1 files · ×1 uses

```tsx
export function LoginStateDot({ state }: { state: Login["state"] })
```

The state of a login as a dot, named for screen readers only: for a row that has no room for `SignInControl`.
