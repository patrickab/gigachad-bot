# `packages/harness-bridge/src/connectors/connectorAt.ts`

Makes a ready-to-install connector from a server address alone by asking the server how it signs in.

A connector is an MCP server agents can name. Someone who has only its address gets a definition here: a name and label from the host, and the kind of sign-in the server's refusal and metadata point to.

Consumes:
- The MCP server at the address and its OAuth metadata
- The connector check of `connector.ts`

Provides:
- A connector with sign-in none, browser or key, or `invalid_input` / `unavailable`

Invariants:
- An address holding a user name or password is refused

Facts:
- The whole question is limited to 15 s, chosen to sit above the 10 s `askServer` allows for the first answer
- Unreadable metadata counts as none, whatever the error, except the caller's or time limit's abort
- A refusal with no readable metadata and no announced browser sign-in is taken as a key sign-in with a Bearer header, unless it looks like a web page's refusal
- The MCP SDK is imported at the first call to keep the package entry light

## Directory

- [`packages/harness-bridge/src/connectors/`](../connectors.md)

## Imports

- [`packages/harness-bridge/src/connectors/connector.ts`](connector.ts.md)
- [`packages/harness-bridge/src/connectors/serverSignIn.ts`](serverSignIn.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`connectorAt`](#interface-connectorAt) | function | ×1 | ×0 | A connector ready to install for the MCP server at `url`. | `packages/harness-bridge/src/connectors/connectorAt.ts:28-39` |

<a id="interface-connectorAt"></a>

**`connectorAt`** · `packages/harness-bridge/src/connectors/connectorAt.ts:28-39` · function · ×1 files · ×0 uses

```ts
export async function connectorAt(input: { url: string; name?: string }, signal?: AbortSignal): Promise<Connector>
```

A connector ready to install for the MCP server at `url`.

- Rejects with `EngineError` `invalid_input` for a bad address or name, `unavailable` when no MCP server answers or its
  sign-in service does not, or with `signal`'s abort
- `name` defaults to one made from the address
