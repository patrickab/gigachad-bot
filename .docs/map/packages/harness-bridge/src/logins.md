# `packages/harness-bridge/src/logins`

Defines what anything needing a login must offer, so that one sign-in flow serves model providers, connectors and more.

A login kind is one sort of thing with logins, such as Pi's model providers. It lists them, signs in and signs out; the flow that drives it, in genai-host, knows only these types. The kinds themselves lie elsewhere: the one for Pi's providers is part of the Pi adapter.

## Boundaries

- Harness-neutral: nothing here names Pi or another agent program

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`logins.ts`](logins/logins.ts.md) | The types by which one sign-in flow reaches everything that needs a login. |

## Imported by

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/connectors/`](connectors.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Login`](logins/logins.ts.md#interface-Login) | type | ×1 | ×3 |  | `packages/harness-bridge/src/logins/logins.ts:18-29` |
| [`LoginId`](logins/logins.ts.md#interface-LoginId) | type | ×1 | ×1 | `&lt;kind>:&lt;name>`, e.g. `provider:anthropic`, `connector:notion`. | `packages/harness-bridge/src/logins/logins.ts:5` |
| [`LoginKind`](logins/logins.ts.md#interface-LoginKind) | type | ×1 | ×2 |  | `packages/harness-bridge/src/logins/logins.ts:31-42` |
| [`SignInInteraction`](logins/logins.ts.md#interface-SignInInteraction) | type | ×1 | ×1 |  | `packages/harness-bridge/src/logins/logins.ts:44-49` |
| [`SignInRefused`](logins/logins.ts.md#interface-SignInRefused) | class | ×1 | ×1 | Its message is shown to the owner as it is, so it quotes neither an answer nor the service's raw reply. | `packages/harness-bridge/src/logins/logins.ts:62` |
| [`loginId`](logins/logins.ts.md#interface-loginId) | function | ×1 | ×1 |  | `packages/harness-bridge/src/logins/logins.ts:9-13` |

**`Login`** · `packages/harness-bridge/src/logins/logins.ts:18-29` · type · ×1 files · ×3 uses

```ts
export type Login
```

**`LoginId`** · `packages/harness-bridge/src/logins/logins.ts:5` · type · ×1 files · ×1 uses

```ts
export type LoginId
```

`<kind>:<name>`, e.g. `provider:anthropic`, `connector:notion`.

**`LoginKind`** · `packages/harness-bridge/src/logins/logins.ts:31-42` · type · ×1 files · ×2 uses

```ts
export type LoginKind
```

**`SignInInteraction`** · `packages/harness-bridge/src/logins/logins.ts:44-49` · type · ×1 files · ×1 uses

```ts
export type SignInInteraction
```

**`SignInRefused`** · `packages/harness-bridge/src/logins/logins.ts:62` · class · ×1 files · ×1 uses

```ts
export class SignInRefused extends Error
```

Its message is shown to the owner as it is, so it quotes neither an answer nor the service's raw reply.

**`loginId`** · `packages/harness-bridge/src/logins/logins.ts:9-13` · function · ×1 files · ×1 uses

```ts
export function loginId(kind: string, name: string): LoginId
```
