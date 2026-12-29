# `packages/agent-factory/src/pi/spawn-subagent-tool.ts`

Adds the tool with which a supervisor's Pi session hands a task to a read-only agent.

It registers `spawn_subagent`; the call itself is carried out by the scout tracker of `actions/spawn-subagent-tool.ts`.

Consumes:
- The tool's description built from the agents' definitions
- The scout tracker that runs a call

Provides:
- The registered tool, or the faulty agent definition that kept it out

Facts:
- A faulty agent definition leaves the tool unregistered, and the caller shows why
- A failing call is answered as a one-line tool error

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
