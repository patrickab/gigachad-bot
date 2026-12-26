# `packages/harness-bridge/src/library/claudeBundle.ts`

Claude's plugin bundle (a folder with `.claude-plugin/plugin.json`) as one general agent with the skills and connectors…

## Directory

- [`packages/harness-bridge/src/library/`](../library.md)

## Imports

- [`packages/harness-bridge/src/connectors/connector.ts`](../connectors/connector.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/library/claudeAgentFile.ts`](claudeAgentFile.ts.md)
- [`packages/harness-bridge/src/library/claudeMcpServers.ts`](claudeMcpServers.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/library/claudeFormats.ts`](claudeFormats.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readClaudeBundle`](#interface-readClaudeBundle) | function | ×1 | ×1 |  | `packages/harness-bridge/src/library/claudeBundle.ts:67-106` |

<a id="interface-readClaudeBundle"></a>

**`readClaudeBundle`** · `packages/harness-bridge/src/library/claudeBundle.ts:67-106` · function · ×1 files · ×1 uses

```ts
export async function readClaudeBundle(path: string): Promise<AgentFormatResult | null>
```
