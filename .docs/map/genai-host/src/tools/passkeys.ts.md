# `genai-host/src/tools/passkeys.ts`

The `use_passkey` and `create_passkey` tools: the user approves, the thread's browser signs, the agent never gets a key.

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/browserSessions.ts`](browserSessions.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/passkeyAuthenticator.ts`](passkeyAuthenticator.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`passkeyTools`](#interface-passkeyTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/passkeys.ts:22` |
| [`PasskeyBrowser`](#interface-PasskeyBrowser) | type | ×0 | ×0 |  | `genai-host/src/tools/passkeys.ts:9` |
| [`createPasskeyTools`](#interface-createPasskeyTools) | function | ×0 | ×0 |  | `genai-host/src/tools/passkeys.ts:24-61` |

<a id="interface-passkeyTools"></a>

**`passkeyTools`** · `genai-host/src/tools/passkeys.ts:22` · constant · ×1 files · ×1 uses

```ts
export const passkeyTools: ToolFactory
```

<a id="interface-PasskeyBrowser"></a>

**`PasskeyBrowser`** · `genai-host/src/tools/passkeys.ts:9` · type · ×0 files · ×0 uses

```ts
export type PasskeyBrowser
```

<a id="interface-createPasskeyTools"></a>

**`createPasskeyTools`** · `genai-host/src/tools/passkeys.ts:24-61` · function · ×0 files · ×0 uses

```ts
export function createPasskeyTools({ secrets }: Pick<ToolDeps, "secrets">, browser: PasskeyBrowser): Tool[]
```
