# `packages/completion-bridge/src/pi/login.ts`

Signing in to a further Claude subscription without touching the login Pi uses.

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/completion-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ClaudeLoginRefused`](#interface-ClaudeLoginRefused) | class | ×1 | ×0 | Why a sign-in ended without a login, in words that quote neither the code nor the provider's answer. | `packages/completion-bridge/src/pi/login.ts:17` |
| [`finishClaudeLogin`](#interface-finishClaudeLogin) | function | ×1 | ×0 | The login for `code`, as the page of a started sign-in shows it; a code without its state belongs to the latest one. | `packages/completion-bridge/src/pi/login.ts:58-69` |
| [`startClaudeLogin`](#interface-startClaudeLogin) | function | ×1 | ×0 | Starts a sign-in and answers the address of Anthropic's page for it. | `packages/completion-bridge/src/pi/login.ts:20-55` |

<a id="interface-ClaudeLoginRefused"></a>

**`ClaudeLoginRefused`** · `packages/completion-bridge/src/pi/login.ts:17` · class · ×1 files · ×0 uses

```ts
export class ClaudeLoginRefused extends Error
```

Why a sign-in ended without a login, in words that quote neither the code nor the provider's answer.

<a id="interface-finishClaudeLogin"></a>

**`finishClaudeLogin`** · `packages/completion-bridge/src/pi/login.ts:58-69` · function · ×1 files · ×0 uses

```ts
export async function finishClaudeLogin(code: string): Promise<OAuthCredential>
```

The login for `code`, as the page of a started sign-in shows it; a code without its state belongs to the latest one.

<a id="interface-startClaudeLogin"></a>

**`startClaudeLogin`** · `packages/completion-bridge/src/pi/login.ts:20-55` · function · ×1 files · ×0 uses

```ts
export async function startClaudeLogin(): Promise<string>
```

Starts a sign-in and answers the address of Anthropic's page for it.
