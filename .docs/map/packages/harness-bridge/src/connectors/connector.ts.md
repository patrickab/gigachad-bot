# `packages/harness-bridge/src/connectors/connector.ts`

The definition of a connector (contract `connectors`): an MCP server defined once and named by agents, the check of…

## Directory

- [`packages/harness-bridge/src/connectors/`](../connectors.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/agents/layerKinds.ts`](../agents/layerKinds.ts.md)
- [`packages/harness-bridge/src/connectors/connectorAt.ts`](connectorAt.ts.md)
- [`packages/harness-bridge/src/connectors/connectorKinds.ts`](connectorKinds.ts.md)
- [`packages/harness-bridge/src/connectors/connectorLogins.ts`](connectorLogins.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/library/claudeBundle.ts`](../library/claudeBundle.ts.md)
- [`packages/harness-bridge/src/library/claudeMcpServers.ts`](../library/claudeMcpServers.ts.md)
- [`packages/harness-bridge/src/library/library.ts`](../library/library.ts.md)
- [`packages/harness-bridge/src/library/storage.ts`](../library/storage.ts.md)
- [`packages/harness-bridge/src/library/types.ts`](../library/types.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](../places/merge.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](../places/resolvePlace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Connector`](#interface-Connector) | type | ×8 | ×33 |  | `packages/harness-bridge/src/connectors/connector.ts:10-19` |
| [`isSameConnectorName`](#interface-isSameConnectorName) | function | ×6 | ×11 | Whether two connector names are the same name: those that differ only in `-` and `_` are. | `packages/harness-bridge/src/connectors/connector.ts:73-75` |
| [`ConnectorSignIn`](#interface-ConnectorSignIn) | type | ×3 | ×8 |  | `packages/harness-bridge/src/connectors/connector.ts:26-35` |
| [`parseConnector`](#interface-parseConnector) | function | ×3 | ×5 | `value` as a connector; rejects with `EngineError` `invalid_input` naming every problem. | `packages/harness-bridge/src/connectors/connector.ts:51-65` |
| [`sameConnection`](#interface-sameConnection) | function | ×3 | ×3 | Same server: equal connection, no headers or environment counting as empty ones. | `packages/harness-bridge/src/connectors/connector.ts:68-70` |
| [`ConnectorSource`](#interface-ConnectorSource) | type | ×2 | ×4 | Where defined connectors come from. | `packages/harness-bridge/src/connectors/connector.ts:38-43` |
| [`ConnectorConnection`](#interface-ConnectorConnection) | type | ×0 | ×0 | `http` is streamable HTTP. `headers` and `env` hold no secret. | `packages/harness-bridge/src/connectors/connector.ts:22-24` |

<a id="interface-Connector"></a>

**`Connector`** · `packages/harness-bridge/src/connectors/connector.ts:10-19` · type · ×8 files · ×33 uses

```ts
export type Connector
```

<a id="interface-isSameConnectorName"></a>

**`isSameConnectorName`** · `packages/harness-bridge/src/connectors/connector.ts:73-75` · function · ×6 files · ×11 uses

```ts
export function isSameConnectorName(left: string, right: string): boolean
```

Whether two connector names are the same name: those that differ only in `-` and `_` are.

<a id="interface-ConnectorSignIn"></a>

**`ConnectorSignIn`** · `packages/harness-bridge/src/connectors/connector.ts:26-35` · type · ×3 files · ×8 uses

```ts
export type ConnectorSignIn
```

<a id="interface-parseConnector"></a>

**`parseConnector`** · `packages/harness-bridge/src/connectors/connector.ts:51-65` · function · ×3 files · ×5 uses

```ts
export function parseConnector(value: unknown): Connector
```

`value` as a connector; rejects with `EngineError` `invalid_input` naming every problem.

<a id="interface-sameConnection"></a>

**`sameConnection`** · `packages/harness-bridge/src/connectors/connector.ts:68-70` · function · ×3 files · ×3 uses

```ts
export function sameConnection(left: Connector, right: Connector): boolean
```

Same server: equal connection, no headers or environment counting as empty ones.

<a id="interface-ConnectorSource"></a>

**`ConnectorSource`** · `packages/harness-bridge/src/connectors/connector.ts:38-43` · type · ×2 files · ×4 uses

```ts
export type ConnectorSource
```

Where defined connectors come from.

<a id="interface-ConnectorConnection"></a>

**`ConnectorConnection`** · `packages/harness-bridge/src/connectors/connector.ts:22-24` · type · ×0 files · ×0 uses

```ts
export type ConnectorConnection
```

`http` is streamable HTTP. `headers` and `env` hold no secret.
