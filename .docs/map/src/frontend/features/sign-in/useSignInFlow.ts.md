# `src/frontend/features/sign-in/useSignInFlow.ts`

Runs one sign-in from start to end by asking the backend about once a second.

Behind the shared sign-in dialog. It starts the flow, sends answers and cancels when the dialog goes away.

Consumes:
- The `/api/logins/sign-in` calls of the data layer

Provides:
- The running flow, its open question, a failure to show and a way to start again
- Unmounting cancels the running flow, also one whose start is not answered yet

Facts:
- An answered question is hidden by its id: a read sent before the answer still holds it
- 409 to an answer means the question closed meanwhile, e.g. by the browser's callback, and is no error
- After a cancel the flow is read once more, since it can have ended as done
- A failed read is retried, so a backend reload does not throw away a sign-in under way elsewhere; a 404 or 5 failures in a row cancel the flow and show the failure

## Directory

- [`src/frontend/features/sign-in/`](../sign-in.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/sign-in/SignInDialog.tsx`](SignInDialog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSignInFlow`](#interface-useSignInFlow) | function | ×1 | ×1 | Sign in to `login` by `method`, from the moment there is one. `onDone` fires once the login is stored. | `src/frontend/features/sign-in/useSignInFlow.ts:50-97` |

<a id="interface-useSignInFlow"></a>

**`useSignInFlow`** · `src/frontend/features/sign-in/useSignInFlow.ts:50-97` · function · ×1 files · ×1 uses

```ts
export function useSignInFlow(login: string, method: LoginMethod | undefined, onDone: () => void)
```

Sign in to `login` by `method`, from the moment there is one. `onDone` fires once the login is stored.
