# `packages/agent-factory/src/pi/register-factory-tool.ts`

Registers the `factory` tool in a Pi session, with the schema of the caller's role and cards for its results.

It is separate from the calls behind the tool because it loads Pi's rendering libraries, which the processes serving engine threads must not pay for. A supervisor's and a task's Pi both register through it.

Consumes:
- The description and schema of the role's actions from the CLI
- The scout tracker of a supervisor session, for `scouts.start`
- The card renderers

Provides:
- The `factory` tool in Pi, run one call at a time, whose failures are error results without details

Facts:
- The role is taken at registration, so the tool is registered again once a session holds a task
- Registering again with another exposure turns a hidden tool visible

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/agent-values.ts`](../actions/agent-values.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/scout-tool.ts`](../actions/scout-tool.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](cards-tui.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerFactoryTool`](#interface-registerFactoryTool) | function | ×1 | ×4 | `view`: the session's card switch (`registerCardRenderers`), shared with the notices. `exposure`: a supervisor session… | `packages/agent-factory/src/pi/register-factory-tool.ts:19-59` |

<a id="interface-registerFactoryTool"></a>

**`registerFactoryTool`** · `packages/agent-factory/src/pi/register-factory-tool.ts:19-59` · function · ×1 files · ×4 uses

```ts
export function registerFactoryTool(
  pi: ExtensionAPI,
  scouts?: ScoutTracker,
  view: CardSwitch = { agentText: false },
  exposure: ToolExposure = "direct",
): void
```

`view`: the session's card switch (`registerCardRenderers`), shared with the notices.
`exposure`: a supervisor session passes `hidden` until the user asks for the factory; re-register to change.
