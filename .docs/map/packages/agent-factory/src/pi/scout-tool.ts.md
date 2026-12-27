# `packages/agent-factory/src/pi/scout-tool.ts`

Offers a supervisor's Pi session the tool that sends a scout to answer a question about the code.

The call and the tracking of its report are defined with the factory's actions, which agent threads use too; this registers the supervisor's variant in Pi.

Consumes:
- The scout tracker and the start schema

Provides:
- The `scout` tool in a supervisor session, whose failures are error results

Facts:
- The schema is the value the `scouts.start` action declares (`agents/scout-params.ts`), so the two cannot differ and the registration starts no child process

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/scout-tool.ts`](../actions/scout-tool.ts.md)
- [`packages/agent-factory/src/agents/scout-params.ts`](../agents/scout-params.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerScoutTool`](#interface-registerScoutTool) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/scout-tool.ts:7-23` |

<a id="interface-registerScoutTool"></a>

**`registerScoutTool`** · `packages/agent-factory/src/pi/scout-tool.ts:7-23` · function · ×1 files · ×1 uses

```ts
export function registerScoutTool(pi: ExtensionAPI, tracker: Pick<ScoutTracker, "call">): void
```
