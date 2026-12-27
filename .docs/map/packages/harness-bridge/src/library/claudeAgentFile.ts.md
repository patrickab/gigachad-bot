# `packages/harness-bridge/src/library/claudeAgentFile.ts`

Reads Claude's agent file as a general agent, as leniently as Claude reads its frontmatter.

Consumes:
- The package's frontmatter split and thinking levels

Provides:
- The agent of one file and an `unapplied` entry for each field without effect here
- The frontmatter and tool-name reading that the bundle and lone skills share

Invariants:
- Nothing is dropped silently: what has no effect becomes a sentence for the owner

Facts:
- An unquoted one-line value holding `: ` or going on behind a list is no YAML, so it is quoted and read again
- A field written without a value counts as absent

## Directory

- [`packages/harness-bridge/src/library/`](../library.md)

## Imports

- [`packages/harness-bridge/src/agents/types.ts`](../agents/types.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/library/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](../places/layerFile.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/library/claudeBundle.ts`](claudeBundle.ts.md)
- [`packages/harness-bridge/src/library/claudeFormats.ts`](claudeFormats.ts.md)
- [`packages/harness-bridge/src/library/claudeMcpServers.ts`](claudeMcpServers.ts.md)
- [`packages/harness-bridge/src/library/library.ts`](library.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UnappliedField`](#interface-UnappliedField) | type | ×2 | ×10 |  | `packages/harness-bridge/src/library/claudeAgentFile.ts:17` |
| [`parseClaudeFile`](#interface-parseClaudeFile) | function | ×2 | ×2 | null: the text has no frontmatter. `EngineError` `invalid_input` when it has one that cannot be read. | `packages/harness-bridge/src/library/claudeAgentFile.ts:71-76` |
| [`AgentFormatResult`](#interface-AgentFormatResult) | type | ×1 | ×2 |  | `packages/harness-bridge/src/library/claudeAgentFile.ts:18` |
| [`ClaudeFile`](#interface-ClaudeFile) | type | ×1 | ×1 |  | `packages/harness-bridge/src/library/claudeAgentFile.ts:19` |
| [`claudeLayers`](#interface-claudeLayers) | function | ×1 | ×1 | The layers an agent file's fields give, and an entry for each other field but `name` and `description`. `connectors`:… | `packages/harness-bridge/src/library/claudeAgentFile.ts:82-107` |
| [`isInheritedModel`](#interface-isInheritedModel) | function | ×1 | ×1 |  | `packages/harness-bridge/src/library/claudeAgentFile.ts:109-111` |
| [`readClaudeAgentFile`](#interface-readClaudeAgentFile) | function | ×1 | ×1 |  | `packages/harness-bridge/src/library/claudeAgentFile.ts:54-68` |

<a id="interface-UnappliedField"></a>

**`UnappliedField`** · `packages/harness-bridge/src/library/claudeAgentFile.ts:17` · type · ×2 files · ×10 uses

```ts
export type UnappliedField
```

<a id="interface-parseClaudeFile"></a>

**`parseClaudeFile`** · `packages/harness-bridge/src/library/claudeAgentFile.ts:71-76` · function · ×2 files · ×2 uses

```ts
export function parseClaudeFile(text: string, path: string): ClaudeFile | null
```

null: the text has no frontmatter. `EngineError` `invalid_input` when it has one that cannot be read.

<a id="interface-AgentFormatResult"></a>

**`AgentFormatResult`** · `packages/harness-bridge/src/library/claudeAgentFile.ts:18` · type · ×1 files · ×2 uses

```ts
export type AgentFormatResult
```

<a id="interface-ClaudeFile"></a>

**`ClaudeFile`** · `packages/harness-bridge/src/library/claudeAgentFile.ts:19` · type · ×1 files · ×1 uses

```ts
export type ClaudeFile
```

<a id="interface-claudeLayers"></a>

**`claudeLayers`** · `packages/harness-bridge/src/library/claudeAgentFile.ts:82-107` · function · ×1 files · ×1 uses

```ts
export function claudeLayers(
  fields: ClaudeFile["fields"],
  connectors: readonly string[] = [],
): { layers: AgentLayers; unapplied: UnappliedField[] }
```

The layers an agent file's fields give, and an entry for each other field but `name` and `description`.
`connectors`: the names of those that come with the agent.

<a id="interface-isInheritedModel"></a>

**`isInheritedModel`** · `packages/harness-bridge/src/library/claudeAgentFile.ts:109-111` · function · ×1 files · ×1 uses

```ts
export function isInheritedModel(model: unknown): boolean
```

<a id="interface-readClaudeAgentFile"></a>

**`readClaudeAgentFile`** · `packages/harness-bridge/src/library/claudeAgentFile.ts:54-68` · function · ×1 files · ×1 uses

```ts
export async function readClaudeAgentFile(path: string): Promise<AgentFormatResult | null>
```
