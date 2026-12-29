# `genai-host/src/logins.ts`

HTTP routes that list, sign in to and sign out of everything that needs a login, through one flow of questions.

Each kind of login, such as a model provider or a connector, plugs into the same flow, so the app needs one sign-in dialog. The flows under way are kept in memory only.

Consumes:
- harness-bridge's login kinds

Provides:
- The /logins routes: list, start a sign-in flow, read, answer and cancel it, and sign out

Invariants:
- No route, log or error may hold what the owner entered
- An error of a login kind other than `SignInRefused` is neither shown nor logged with its text, because it can quote a login
- One flow runs per login: a new one cancels the older ones and waits for them to end, since two would listen on the same port

State:
- Flows in memory; an ended one is forgotten after 10 minutes, a running one fails after 30 minutes

Facts:
- server.ts serves /logins/renew itself and puts every /logins route behind the full token

## Directory

- [`genai-host/src/`](../src.md)

## Imports

- [`genai-host/src/answer-schemas.ts`](answer-schemas.ts.md)
- [`genai-host/src/auth.ts`](auth.ts.md)
- [`genai-host/src/json.ts`](json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Logins`](#interface-Logins) | type | ×1 | ×1 |  | `genai-host/src/logins.ts:128-131` |
| [`createLogins`](#interface-createLogins) | function | ×1 | ×1 |  | `genai-host/src/logins.ts:135-226` |
| [`SignInFlow`](#interface-SignInFlow) | type | ×0 | ×0 |  | `genai-host/src/logins.ts:22` |

<a id="interface-Logins"></a>

**`Logins`** · `genai-host/src/logins.ts:128-131` · type · ×1 files · ×1 uses

```ts
export type Logins
```

<a id="interface-createLogins"></a>

**`createLogins`** · `genai-host/src/logins.ts:135-226` · function · ×1 files · ×1 uses

```ts
export function createLogins(kinds: LoginKind[]): Logins
```

<a id="interface-SignInFlow"></a>

**`SignInFlow`** · `genai-host/src/logins.ts:22` · type · ×0 files · ×0 uses

```ts
export type SignInFlow
```
