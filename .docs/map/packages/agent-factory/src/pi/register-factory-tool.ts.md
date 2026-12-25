# `packages/agent-factory/src/pi/register-factory-tool.ts`

Registers the `factory` tool in a Pi session: `tool.ts` makes its calls, `cards-tui.ts` draws its results.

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
