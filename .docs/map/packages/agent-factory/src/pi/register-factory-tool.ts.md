# `packages/agent-factory/src/pi/register-factory-tool.ts`

Registers the `factory` tool in a Pi session, with the schema of the caller's role and cards for its results.

It is separate from the calls behind the tool because it loads Pi's rendering libraries, which the processes serving engine threads must not pay for. Both a supervisor's or task's Pi and a reviewer's or orchestrator's Pi register through it.

Consumes:
- The description and schema of the role's actions from the CLI
- The scout tracker of a supervisor session, for `scouts.start`
- The card renderers

Provides:
- The `factory` tool in Pi, run one call at a time, whose failures are error results without details

Facts:
- The role is taken at registration, so a warm Pi registers again at each session start
- Registering again with another exposure turns a hidden tool visible

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](cards-tui.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](scout-tool.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](reviewer-tool.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerFactoryTool`](#interface-registerFactoryTool) | function | ×2 | ×8 | `view`: the session's card switch (`registerCardRenderers`), shared with the notices. `exposure`: a supervisor session… | `packages/agent-factory/src/pi/register-factory-tool.ts:19-59` |

<a id="interface-registerFactoryTool"></a>

**`registerFactoryTool`** · `packages/agent-factory/src/pi/register-factory-tool.ts:19-59` · function · ×2 files · ×8 uses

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
