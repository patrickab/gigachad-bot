# `packages/harness-bridge/src/connectors/connector.ts`

Defines a connector, an MCP server that agents name, with how to reach it and sign in, and validates definitions.

Consumes:
- The engine contract's error type and the package's value checks

Provides:
- The connector type and the source that lists and finds connectors; a given version stays readable after an update or removal
- Validation that keeps known fields only and reports every problem at once as `invalid_input`
- Comparison of two connectors' servers, missing headers or environment counting as empty, and of names, where `-` and `_` are the same

Invariants:
- A definition holds no secret: headers, environment, arguments and sign-in settings only say where a secret goes
- A key sign-in goes into a header for `http` and into an environment variable for `stdio`; a browser sign-in needs `http`

Facts:
- Only `http` (streamable HTTP) and `stdio` connections exist; `sse` is refused by name
- The no-secret rule is not checked by the validation: it accepts any string as a header or environment value
- The contract's MCP server type uses this file's sign-in type, and this file imports the contract's error class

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
| [`Connector`](#interface-Connector) | type | ×8 | ×31 |  | `packages/harness-bridge/src/connectors/connector.ts:7-16` |
| [`isSameConnectorName`](#interface-isSameConnectorName) | function | ×6 | ×10 | Names that differ only in `-` and `_` are the same. | `packages/harness-bridge/src/connectors/connector.ts:70-72` |
| [`ConnectorSignIn`](#interface-ConnectorSignIn) | type | ×3 | ×8 |  | `packages/harness-bridge/src/connectors/connector.ts:23-32` |
| [`parseConnector`](#interface-parseConnector) | function | ×3 | ×5 | `value` as a connector, known fields only; throws `EngineError` `invalid_input` naming every problem. | `packages/harness-bridge/src/connectors/connector.ts:48-62` |
| [`sameConnection`](#interface-sameConnection) | function | ×3 | ×3 | Same server: equal connection, no headers or environment counting as empty ones. | `packages/harness-bridge/src/connectors/connector.ts:65-67` |
| [`ConnectorSource`](#interface-ConnectorSource) | type | ×2 | ×2 | Where defined connectors come from. | `packages/harness-bridge/src/connectors/connector.ts:35-40` |
| [`ConnectorConnection`](#interface-ConnectorConnection) | type | ×0 | ×0 | `http` is streamable HTTP. `headers` and `env` hold no secret. | `packages/harness-bridge/src/connectors/connector.ts:19-21` |

<a id="interface-Connector"></a>

**`Connector`** · `packages/harness-bridge/src/connectors/connector.ts:7-16` · type · ×8 files · ×31 uses

```ts
export type Connector
```

<a id="interface-isSameConnectorName"></a>

**`isSameConnectorName`** · `packages/harness-bridge/src/connectors/connector.ts:70-72` · function · ×6 files · ×10 uses

```ts
export function isSameConnectorName(left: string, right: string): boolean
```

Names that differ only in `-` and `_` are the same.

<a id="interface-ConnectorSignIn"></a>

**`ConnectorSignIn`** · `packages/harness-bridge/src/connectors/connector.ts:23-32` · type · ×3 files · ×8 uses

```ts
export type ConnectorSignIn
```

<a id="interface-parseConnector"></a>

**`parseConnector`** · `packages/harness-bridge/src/connectors/connector.ts:48-62` · function · ×3 files · ×5 uses

```ts
export function parseConnector(value: unknown): Connector
```

`value` as a connector, known fields only; throws `EngineError` `invalid_input` naming every problem.

<a id="interface-sameConnection"></a>

**`sameConnection`** · `packages/harness-bridge/src/connectors/connector.ts:65-67` · function · ×3 files · ×3 uses

```ts
export function sameConnection(left: Connector, right: Connector): boolean
```

Same server: equal connection, no headers or environment counting as empty ones.

<a id="interface-ConnectorSource"></a>

**`ConnectorSource`** · `packages/harness-bridge/src/connectors/connector.ts:35-40` · type · ×2 files · ×2 uses

```ts
export type ConnectorSource
```

Where defined connectors come from.

<a id="interface-ConnectorConnection"></a>

**`ConnectorConnection`** · `packages/harness-bridge/src/connectors/connector.ts:19-21` · type · ×0 files · ×0 uses

```ts
export type ConnectorConnection
```

`http` is streamable HTTP. `headers` and `env` hold no secret.
