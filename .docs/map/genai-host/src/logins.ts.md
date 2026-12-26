# `genai-host/src/logins.ts`

The one sign-in flow for everything that needs a login (contracts sign-in, genai-host-routes). It knows no service:…

## Directory

- [`genai-host/src/`](../src.md)

## Imports

- [`genai-host/src/json.ts`](json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Logins`](#interface-Logins) | type | ×1 | ×1 |  | `genai-host/src/logins.ts:148-151` |
| [`createLogins`](#interface-createLogins) | function | ×1 | ×1 |  | `genai-host/src/logins.ts:155-246` |
| [`SignInFlow`](#interface-SignInFlow) | type | ×0 | ×0 |  | `genai-host/src/logins.ts:37-46` |

<a id="interface-Logins"></a>

**`Logins`** · `genai-host/src/logins.ts:148-151` · type · ×1 files · ×1 uses

```ts
export type Logins
```

<a id="interface-createLogins"></a>

**`createLogins`** · `genai-host/src/logins.ts:155-246` · function · ×1 files · ×1 uses

```ts
export function createLogins(kinds: LoginKind[]): Logins
```

<a id="interface-SignInFlow"></a>

**`SignInFlow`** · `genai-host/src/logins.ts:37-46` · type · ×0 files · ×0 uses

```ts
export type SignInFlow
```
