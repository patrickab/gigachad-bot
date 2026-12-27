# `packages/agent-factory/src/pi/spawn-subagent-tool.ts`

Registers the `spawn_subagent` tool (`actions/spawn-subagent-tool.ts`) in a supervisor's Pi session.

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/spawn-subagent-tool.ts`](../actions/spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/agents/subagents.ts`](../agents/subagents.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerSpawnSubagentTool`](#interface-registerSpawnSubagentTool) | function | ×1 | ×1 | Answers the faulty definition that kept the tool from being registered, else null. | `packages/agent-factory/src/pi/spawn-subagent-tool.ts:13-37` |

<a id="interface-registerSpawnSubagentTool"></a>

**`registerSpawnSubagentTool`** · `packages/agent-factory/src/pi/spawn-subagent-tool.ts:13-37` · function · ×1 files · ×1 uses

```ts
export function registerSpawnSubagentTool(pi: ExtensionAPI, tracker: Pick<ScoutTracker, "call">): PlaceError | null
```

Answers the faulty definition that kept the tool from being registered, else null.
