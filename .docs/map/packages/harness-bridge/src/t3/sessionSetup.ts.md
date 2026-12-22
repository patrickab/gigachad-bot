# `packages/harness-bridge/src/t3/sessionSetup.ts`

Replacing a t3 session's agent definition (`setAgent`); declares no capability: `setAgent` needs none.

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`setAgent`](#interface-setAgent) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/sessionSetup.ts:22-33` |

<a id="interface-setAgent"></a>

**`setAgent`** · `packages/harness-bridge/src/t3/sessionSetup.ts:22-33` · function · ×0 files · ×0 uses

```ts
export async function setAgent(
  wire: Wire,
  definitions: ThreadDefinitions,
  id: SessionId,
  agent: AgentDefinition,
): Promise<void>
```
