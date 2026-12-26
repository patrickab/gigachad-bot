# `packages/harness-bridge/src/library`

Keeps the agents, skills and connectors the owner installed, in every version, and offers them to agent threads.

A connector is an MCP server defined once and named by agents; a bundle is an agent together with skills and connectors it brings. Threads can be fixed to one version of an installed agent, so what an update or a removal replaces stays readable. The caller finds and downloads the content; the library copies it.

An install takes the lock that all processes share, copies the content into a folder of its own and reads it there: an agent through one of the formats the library was opened with, by default Claude's plugin bundle and Claude's agent file (`claudeFormats.ts`). `library.ts` checks it, gives what it brings free names and fixes the agent to them. `storage.ts` then replaces the index file, and only from then on the install exists; when a step before fails, the copied folder is removed. Reading takes no lock.

## Boundaries

- Names no harness and uses no network
- Nobody else reads or writes the files in the library's folder

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`claudeAgentFile.ts`](library/claudeAgentFile.ts.md)   | Claude's agent file (`*.md` with frontmatter) as a general agent (contract `agent-library`), and the reading of… |
| [`claudeBundle.ts`](library/claudeBundle.ts.md)         | Claude's plugin bundle (a folder with `.claude-plugin/plugin.json`) as one general agent with the skills and connectors… |
| [`claudeFormats.ts`](library/claudeFormats.ts.md)       | The outside agent formats the library reads by itself (contract `agent-library`): Claude's plugin bundle and Claude's… |
| [`claudeMcpServers.ts`](library/claudeMcpServers.ts.md) | The MCP servers of a Claude bundle (`.mcp.json`, `mcpServers` of plugin.json) as connectors (contract `connectors`). |
| [`library.ts`](library/library.ts.md)                   | `openLibrary` (contract `agent-library`): installs, previews, updates, lists and removes agents, skills and connectors,… |
| [`storage.ts`](library/storage.ts.md)                   | The library's files on disk: the index of everything ever installed and the copied content. Internal to `library.ts`. |
| [`types.ts`](library/types.ts.md)                       | Public types of contract `agent-library`: what the owner installed (agents, skills, connectors), the operations on it… |

## Imports from

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/agents/`](agents.md)
- [`packages/harness-bridge/src/connectors/`](connectors.md)
- [`packages/harness-bridge/src/places/`](places.md)

## Imported by

- [`packages/harness-bridge/src/`](../src.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openLibrary`](library/library.ts.md#interface-openLibrary) | function | ×1 | ×0 |  | `packages/harness-bridge/src/library/library.ts:54-138` |

**`openLibrary`** · `packages/harness-bridge/src/library/library.ts:54-138` · function · ×1 files · ×0 uses

```ts
export function openLibrary(options: LibraryOptions = {}): Library
```
