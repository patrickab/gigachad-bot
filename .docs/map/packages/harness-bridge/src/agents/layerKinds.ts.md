# `packages/harness-bridge/src/agents/layerKinds.ts`

Checks an agent's definition and turns its model, thinking, prompts, tools and skills into thread settings.

An agent is made of optional layers. Each kind here validates its own value and says what it changes in a thread; the registry applies them, and agent sources check the same values when reading agents.

Consumes:
- The owner's prompt files, by default under the owner's prompts folder
- What a harness adapter says about its built-in tools and global instruction files
- The tool servers' tool names

Provides:
- The built-in layer kinds
- A check of an agent that collects every problem of its fields and layers, and answers only the valid layers
- The check of the fields and built-in layers alone, which needs no harness or other option

Invariants:
- A kind never sees the base role: it replaces by hiding everything and listing its own values
- A missing prompt rejects; a missing skill, model alias or unknown tool is an issue

Facts:
- A tool name is taken as built-in first, then as a tool server's, then as `<connector>/<tool>`
- Each built-in kind's value check is a parser of its own, shared by the layer kind and by the check without options

## Directory

- [`packages/harness-bridge/src/agents/`](../agents.md)

## Imports

- [`packages/harness-bridge/src/agents/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/connectors/connector.ts`](../connectors/connector.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](../places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/ownerFolders.ts`](../places/ownerFolders.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/agents/ownAgentSource.ts`](ownAgentSource.ts.md)
- [`packages/harness-bridge/src/agents/registry.ts`](registry.ts.md)
- [`packages/harness-bridge/src/library/library.ts`](../library/library.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentProblems`](#interface-agentProblems) | function | ×2 | ×2 | Every problem that the agent's fields and built-in layers show by themselves, each naming its field. | `packages/harness-bridge/src/agents/layerKinds.ts:99-101` |
| [`UncheckedAgent`](#interface-UncheckedAgent) | type | ×1 | ×1 | An agent as someone wrote it: nothing says yet that its fields have their types. | `packages/harness-bridge/src/agents/layerKinds.ts:34-39` |
| [`builtinLayerKinds`](#interface-builtinLayerKinds) | function | ×1 | ×1 |  | `packages/harness-bridge/src/agents/layerKinds.ts:87-96` |
| [`checkAgent`](#interface-checkAgent) | function | ×1 | ×1 | Every problem of the agent, each naming its field, and its valid layers of `kinds` in the order of `kinds`. | `packages/harness-bridge/src/agents/layerKinds.ts:104-124` |

<a id="interface-agentProblems"></a>

**`agentProblems`** · `packages/harness-bridge/src/agents/layerKinds.ts:99-101` · function · ×2 files · ×2 uses

```ts
export function agentProblems(agent: UncheckedAgent): string[]
```

Every problem that the agent's fields and built-in layers show by themselves, each naming its field.

<a id="interface-UncheckedAgent"></a>

**`UncheckedAgent`** · `packages/harness-bridge/src/agents/layerKinds.ts:34-39` · type · ×1 files · ×1 uses

```ts
export type UncheckedAgent
```

An agent as someone wrote it: nothing says yet that its fields have their types.

<a id="interface-builtinLayerKinds"></a>

**`builtinLayerKinds`** · `packages/harness-bridge/src/agents/layerKinds.ts:87-96` · function · ×1 files · ×1 uses

```ts
export function builtinLayerKinds(options: KindOptions): LayerKind[]
```

<a id="interface-checkAgent"></a>

**`checkAgent`** · `packages/harness-bridge/src/agents/layerKinds.ts:104-124` · function · ×1 files · ×1 uses

```ts
export function checkAgent<Kind extends LayerParser>(
  agent: UncheckedAgent,
  kinds: readonly Kind[],
): { problems: string[]; layers: { kind: Kind; value: Json }[] }
```

Every problem of the agent, each naming its field, and its valid layers of `kinds` in the order of `kinds`.
