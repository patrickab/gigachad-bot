# `src/t3/agentDefinition.ts`

The one place that decides whether the fork can honour an agent definition, a harness's bareness or an output schema,…

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`definitionLaunchFields`](#interface-definitionLaunchFields) | function | ×1 | ×1 | Fields of `orchestration.launchThread` that carry the definition; rejects what the fork cannot honour. | `src/t3/agentDefinition.ts:13-24` |
| [`outputSchemaDispatchFields`](#interface-outputSchemaDispatchFields) | function | ×1 | ×1 | Fields of `message.dispatch` that carry the output schema; rejects any schema for now. | `src/t3/agentDefinition.ts:27-30` |

<a id="interface-definitionLaunchFields"></a>

**`definitionLaunchFields`** · `src/t3/agentDefinition.ts:13-24` · function · ×1 files · ×1 uses

```ts
export function definitionLaunchFields(harness: string, agent: AgentDefinition): Record<string, never>
```

Fields of `orchestration.launchThread` that carry the definition; rejects what the fork cannot honour.

<a id="interface-outputSchemaDispatchFields"></a>

**`outputSchemaDispatchFields`** · `src/t3/agentDefinition.ts:27-30` · function · ×1 files · ×1 uses

```ts
export function outputSchemaDispatchFields(outputSchema: JsonSchema | undefined): Record<string, never>
```

Fields of `message.dispatch` that carry the output schema; rejects any schema for now.
