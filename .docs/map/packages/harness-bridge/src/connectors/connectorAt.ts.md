# `packages/harness-bridge/src/connectors/connectorAt.ts`

Makes a connector from an address alone (contract `connectors`): asks the server there who it is and how it signs in.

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
| [`connectorAt`](#interface-connectorAt) | function | ×1 | ×0 | A connector ready to install for the MCP server at `url`. | `packages/harness-bridge/src/connectors/connectorAt.ts:32-43` |

<a id="interface-connectorAt"></a>

**`connectorAt`** · `packages/harness-bridge/src/connectors/connectorAt.ts:32-43` · function · ×1 files · ×0 uses

```ts
export async function connectorAt(input: { url: string; name?: string }, signal?: AbortSignal): Promise<Connector>
```

A connector ready to install for the MCP server at `url`.

- Rejects with `EngineError` `invalid_input` for a bad address or name, `unavailable` when no MCP server answers or its
  sign-in service does not, or with `signal`'s abort
- `name` defaults to one made from the address
