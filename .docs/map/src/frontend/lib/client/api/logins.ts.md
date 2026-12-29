# `src/frontend/lib/client/api/logins.ts`

Backend calls to sign in to and out of any service that needs a login, such as a model provider.

A sign-in is a running flow on the backend that may ask the user questions; callers start it, poll it, answer and cancel it here.

Consumes:
- Backend routes under `/api/logins`, open to logins with host access

Provides:
- The logins of one kind, sign-in flows with their questions, and sign-out
- A refusal's text can be shown to the user as it is

Facts:
- No event announces a change of a sign-in: callers have to ask again
- A newly started flow asks nothing yet; its questions appear on a later read
- Starting a sign-in cancels a running one of the same login
- A sign-in cancelled at the last moment can still end as `done`
- Answering a question that is no longer open rejects with ApiError 409

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Login`](#interface-Login) | type | ×3 | ×7 |  | `src/frontend/lib/client/api/logins.ts:6` |
| [`LoginMethod`](#interface-LoginMethod) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/logins.ts:7` |
| [`SignInFlow`](#interface-SignInFlow) | type | ×2 | ×6 |  | `src/frontend/lib/client/api/logins.ts:8` |
| [`SignInQuestion`](#interface-SignInQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/logins.ts:9` |
| [`answerSignIn`](#interface-answerSignIn) | function | ×1 | ×1 | Answer an open question; rejects with ApiError 409 when it is no longer open. | `src/frontend/lib/client/api/logins.ts:27-29` |
| [`cancelSignIn`](#interface-cancelSignIn) | function | ×1 | ×1 | Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`. | `src/frontend/lib/client/api/logins.ts:32-34` |
| [`fetchLogins`](#interface-fetchLogins) | function | ×1 | ×1 | What can be signed in to, of one `kind` such as `provider`. | `src/frontend/lib/client/api/logins.ts:12-14` |
| [`fetchSignIn`](#interface-fetchSignIn) | function | ×1 | ×2 | The state of a running sign-in; no event announces a change, so ask again. | `src/frontend/lib/client/api/logins.ts:22-24` |
| [`signOut`](#interface-signOut) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/logins.ts:36-38` |
| [`startSignIn`](#interface-startSignIn) | function | ×1 | ×1 | Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions. | `src/frontend/lib/client/api/logins.ts:17-19` |

<a id="interface-Login"></a>

**`Login`** · `src/frontend/lib/client/api/logins.ts:6` · type · ×3 files · ×7 uses

```ts
export type Login
```

<a id="interface-LoginMethod"></a>

**`LoginMethod`** · `src/frontend/lib/client/api/logins.ts:7` · type · ×2 files · ×4 uses

```ts
export type LoginMethod
```

<a id="interface-SignInFlow"></a>

**`SignInFlow`** · `src/frontend/lib/client/api/logins.ts:8` · type · ×2 files · ×6 uses

```ts
export type SignInFlow
```

<a id="interface-SignInQuestion"></a>

**`SignInQuestion`** · `src/frontend/lib/client/api/logins.ts:9` · type · ×1 files · ×1 uses

```ts
export type SignInQuestion
```

<a id="interface-answerSignIn"></a>

**`answerSignIn`** · `src/frontend/lib/client/api/logins.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function answerSignIn(flow: string, question: string, value: string): Promise<void>
```

Answer an open question; rejects with ApiError 409 when it is no longer open.

<a id="interface-cancelSignIn"></a>

**`cancelSignIn`** · `src/frontend/lib/client/api/logins.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function cancelSignIn(flow: string): Promise<void>
```

Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`.

<a id="interface-fetchLogins"></a>

**`fetchLogins`** · `src/frontend/lib/client/api/logins.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function fetchLogins(kind: string, signal?: AbortSignal): Promise<Login[]>
```

What can be signed in to, of one `kind` such as `provider`.

<a id="interface-fetchSignIn"></a>

**`fetchSignIn`** · `src/frontend/lib/client/api/logins.ts:22-24` · function · ×1 files · ×2 uses

```ts
export async function fetchSignIn(flow: string, signal?: AbortSignal): Promise<SignInFlow>
```

The state of a running sign-in; no event announces a change, so ask again.

<a id="interface-signOut"></a>

**`signOut`** · `src/frontend/lib/client/api/logins.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function signOut(login: string): Promise<void>
```

<a id="interface-startSignIn"></a>

**`startSignIn`** · `src/frontend/lib/client/api/logins.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function startSignIn(login: string, method: LoginMethod): Promise<SignInFlow>
```

Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions.
