# `packages/harness-bridge/src/connectors/serverSignIn.ts`

Asks a remote MCP server who it is and whether a client without a login is refused.

Consumes:
- The streamable HTTP server at the given address

Provides:
- The 401 refusal when the server wants a login, else none; `unavailable` when no MCP server answers in time

Facts:
- The question is limited to 10 s; closing the client on abort ends requests that take no signal
- Errors name the host alone, since an address can hold a secret
- The MCP SDK is imported at the first question because loading it is slow

## Directory

- [`packages/harness-bridge/src/connectors/`](../connectors.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/harness-bridge/src/connectors/connectorAt.ts`](connectorAt.ts.md)
- [`packages/harness-bridge/src/connectors/connectorKinds.ts`](connectorKinds.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`askServer`](#interface-askServer) | function | ×1 | ×1 | Connects to the streamable http server without a login; any address answering 401 counts as a server that refuses.… | `packages/harness-bridge/src/connectors/serverSignIn.ts:28-67` |
| [`needsSignIn`](#interface-needsSignIn) | function | ×1 | ×1 | Whether the server refuses a client without a login. Rejects as `askServer` does. | `packages/harness-bridge/src/connectors/serverSignIn.ts:19-22` |
| [`noServerAt`](#interface-noServerAt) | function | ×1 | ×1 | Names the host alone: an address can hold a secret. | `packages/harness-bridge/src/connectors/serverSignIn.ts:70-72` |

<a id="interface-askServer"></a>

**`askServer`** · `packages/harness-bridge/src/connectors/serverSignIn.ts:28-67` · function · ×1 files · ×1 uses

```ts
export async function askServer(server: HttpServer, signal?: AbortSignal): Promise<ServerAnswer>
```

Connects to the streamable http server without a login; any address answering 401 counts as a server that refuses.
Rejects with `EngineError` `unavailable` when no MCP server answers in time, or with `signal`'s abort.

<a id="interface-needsSignIn"></a>

**`needsSignIn`** · `packages/harness-bridge/src/connectors/serverSignIn.ts:19-22` · function · ×1 files · ×1 uses

```ts
export async function needsSignIn(server: HttpServer, signal?: AbortSignal): Promise<boolean>
```

Whether the server refuses a client without a login. Rejects as `askServer` does.

<a id="interface-noServerAt"></a>

**`noServerAt`** · `packages/harness-bridge/src/connectors/serverSignIn.ts:70-72` · function · ×1 files · ×1 uses

```ts
export function noServerAt(url: string): EngineError
```

Names the host alone: an address can hold a secret.
