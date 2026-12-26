# `packages/harness-bridge/src/library/claudeMcpServers.ts`

The MCP servers of a Claude bundle (`.mcp.json`, `mcpServers` of plugin.json) as connectors (contract `connectors`).

## Directory

- [`packages/harness-bridge/src/library/`](../library.md)

## Imports

- [`packages/harness-bridge/src/connectors/connector.ts`](../connectors/connector.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/library/claudeAgentFile.ts`](claudeAgentFile.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/library/claudeBundle.ts`](claudeBundle.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BUNDLE_FOLDER_VARIABLE`](#interface-BUNDLE_FOLDER_VARIABLE) | constant | ×1 | ×1 | How texts of a bundle name the folder it lies in. | `packages/harness-bridge/src/library/claudeMcpServers.ts:13` |
| [`claudeConnectors`](#interface-claudeConnectors) | function | ×1 | ×1 | `value`: the servers by name, with or without the wrapper `mcpServers`. | `packages/harness-bridge/src/library/claudeMcpServers.ts:38-62` |
| [`withBundleFolder`](#interface-withBundleFolder) | function | ×1 | ×3 |  | `packages/harness-bridge/src/library/claudeMcpServers.ts:33-35` |

<a id="interface-BUNDLE_FOLDER_VARIABLE"></a>

**`BUNDLE_FOLDER_VARIABLE`** · `packages/harness-bridge/src/library/claudeMcpServers.ts:13` · constant · ×1 files · ×1 uses

```ts
export const BUNDLE_FOLDER_VARIABLE
```

How texts of a bundle name the folder it lies in.

<a id="interface-claudeConnectors"></a>

**`claudeConnectors`** · `packages/harness-bridge/src/library/claudeMcpServers.ts:38-62` · function · ×1 files · ×1 uses

```ts
export function claudeConnectors(value: unknown, bundle: Bundle, unapplied: UnappliedField[]): Connector[]
```

`value`: the servers by name, with or without the wrapper `mcpServers`.

<a id="interface-withBundleFolder"></a>

**`withBundleFolder`** · `packages/harness-bridge/src/library/claudeMcpServers.ts:33-35` · function · ×1 files · ×3 uses

```ts
export function withBundleFolder(text: string, folder: string): string
```
