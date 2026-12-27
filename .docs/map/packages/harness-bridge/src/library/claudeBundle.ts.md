# `packages/harness-bridge/src/library/claudeBundle.ts`

Reads Claude's plugin bundle as one agent with the skills and connectors it brings.

Consumes:
- A folder with `.claude-plugin/plugin.json`, the Claude agent file reader and the MCP server reader

Provides:
- The agent, its skills and connectors, and an `unapplied` entry for everything without effect here

Invariants:
- Files are never rewritten: the prompt says which folder `${CLAUDE_PLUGIN_ROOT}` stands for
- A place `plugin.json` names outside the bundle is not read

Facts:
- One agent file gives the agent's prompt and layers; with several, they and all commands stay files the prompt lists
- A bundle whose only agent file has unreadable frontmatter is refused: running it without its limits is not what the bundle says
- Facts about the bundle such as version and author are not reported as unapplied, since they have no effect in Claude either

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
