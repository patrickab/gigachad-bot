# `packages/harness-bridge/src/connectors`

Defines connectors, the MCP servers agents name, and gives them to agent threads and to the sign-in flow.

A connector is an MCP server defined once and named by any agent, instead of being written out in each setup. It can be made from an address alone: the server there is asked who it is and how it signs in. When an agent is resolved for a thread, each connector it names is looked up in the sources given (the first that has the name wins) and becomes a server of the thread; one that is unknown, not signed in, or whose login cannot be read is left out and reported as an issue. The same connectors, unless defined without a sign-in, are listed as logins for the shared sign-in flow. The harness adapter keeps the logins themselves behind an interface defined here. A server that signs in by browser and has no stored login is asked once whether it needs one at all; the answer is kept in memory.

## Boundaries

- Names no harness and imports nothing of `pi/`
- Definitions, issues and logins shown hold no secret

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`connector.ts`](connectors/connector.ts.md)             | The definition of a connector (contract `connectors`): an MCP server defined once and named by agents, the check of… |
| [`connectorAt.ts`](connectors/connectorAt.ts.md)         | Makes a connector from an address alone (contract `connectors`): asks the server there who it is and how it signs in. |
| [`connectorKinds.ts`](connectors/connectorKinds.ts.md)   | What connectors add to agents and to the sign-in flow (contracts `connectors`, `wave-agent-library-specification-237`):… |
| [`connectorLogins.ts`](connectors/connectorLogins.ts.md) | What a harness offers for the logins of connectors (contract `wave-agent-library-specification-237`): one login per… |
| [`serverSignIn.ts`](connectors/serverSignIn.ts.md)       | Asks an MCP server who it is and whether it needs a login. Internal. |

## Imports from

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/agents/`](agents.md)
- [`packages/harness-bridge/src/logins/`](logins.md)

## Imported by

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/agents/`](agents.md)
- [`packages/harness-bridge/src/library/`](library.md)
- [`packages/harness-bridge/src/places/`](places.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Connector`](connectors/connector.ts.md#interface-Connector) | type | ×5 | ×13 |  | `packages/harness-bridge/src/connectors/connector.ts:10-19` |
| [`isSameConnectorName`](connectors/connector.ts.md#interface-isSameConnectorName) | function | ×5 | ×9 | Whether two connector names are the same name: those that differ only in `-` and `_` are. | `packages/harness-bridge/src/connectors/connector.ts:73-75` |
| [`ConnectorSignIn`](connectors/connector.ts.md#interface-ConnectorSignIn) | type | ×2 | ×5 |  | `packages/harness-bridge/src/connectors/connector.ts:26-35` |
| [`parseConnector`](connectors/connector.ts.md#interface-parseConnector) | function | ×2 | ×3 | `value` as a connector; rejects with `EngineError` `invalid_input` naming every problem. | `packages/harness-bridge/src/connectors/connector.ts:51-65` |
| [`sameConnection`](connectors/connector.ts.md#interface-sameConnection) | function | ×2 | ×2 | Same server: equal connection, no headers or environment counting as empty ones. | `packages/harness-bridge/src/connectors/connector.ts:68-70` |
| [`ConnectorSource`](connectors/connector.ts.md#interface-ConnectorSource) | type | ×1 | ×1 | Where defined connectors come from. | `packages/harness-bridge/src/connectors/connector.ts:38-43` |
| [`connectorAt`](connectors/connectorAt.ts.md#interface-connectorAt) | function | ×1 | ×0 | A connector ready to install for the MCP server at `url`. | `packages/harness-bridge/src/connectors/connectorAt.ts:32-43` |

**`Connector`** · `packages/harness-bridge/src/connectors/connector.ts:10-19` · type · ×5 files · ×13 uses

```ts
export type Connector
```

**`isSameConnectorName`** · `packages/harness-bridge/src/connectors/connector.ts:73-75` · function · ×5 files · ×9 uses

```ts
export function isSameConnectorName(left: string, right: string): boolean
```

Whether two connector names are the same name: those that differ only in `-` and `_` are.

**`ConnectorSignIn`** · `packages/harness-bridge/src/connectors/connector.ts:26-35` · type · ×2 files · ×5 uses

```ts
export type ConnectorSignIn
```

**`parseConnector`** · `packages/harness-bridge/src/connectors/connector.ts:51-65` · function · ×2 files · ×3 uses

```ts
export function parseConnector(value: unknown): Connector
```

`value` as a connector; rejects with `EngineError` `invalid_input` naming every problem.

**`sameConnection`** · `packages/harness-bridge/src/connectors/connector.ts:68-70` · function · ×2 files · ×2 uses

```ts
export function sameConnection(left: Connector, right: Connector): boolean
```

Same server: equal connection, no headers or environment counting as empty ones.

**`ConnectorSource`** · `packages/harness-bridge/src/connectors/connector.ts:38-43` · type · ×1 files · ×1 uses

```ts
export type ConnectorSource
```

Where defined connectors come from.

**`connectorAt`** · `packages/harness-bridge/src/connectors/connectorAt.ts:32-43` · function · ×1 files · ×0 uses

```ts
export async function connectorAt(input: { url: string; name?: string }, signal?: AbortSignal): Promise<Connector>
```

A connector ready to install for the MCP server at `url`.

- Rejects with `EngineError` `invalid_input` for a bad address or name, `unavailable` when no MCP server answers or its
  sign-in service does not, or with `signal`'s abort
- `name` defaults to one made from the address
