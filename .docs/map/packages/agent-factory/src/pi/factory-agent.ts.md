# `packages/agent-factory/src/pi/factory-agent.ts`

The extension every factory pi loads first. One pi serves any role: the role (`FACTORY_AGENT_ROLE`) and the other agent…

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/stats/tool-failures.ts`](../stats/tool-failures.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)

## Imported by

- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](reviewer-tool.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerVariants`](#interface-registerVariants) | function | ×1 | ×1 | Loads each variant's registrations into `pi` so that every tool name is registered once. | `packages/agent-factory/src/pi/factory-agent.ts:101-140` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/agent-factory/src/pi/factory-agent.ts:142-201` |

<a id="interface-registerVariants"></a>

**`registerVariants`** · `packages/agent-factory/src/pi/factory-agent.ts:101-140` · function · ×1 files · ×1 uses

```ts
export function registerVariants<Variant extends string>(
  pi: ExtensionAPI,
  variants: readonly Variant[],
  current: () => Variant | undefined,
  load: (variant: Variant, variantPi: ExtensionAPI) => void,
): void
```

Loads each variant's registrations into `pi` so that every tool name is registered once.
- A call of a tool runs the variant `current()` names; a variant without that tool refuses the call
- A variant's event handlers run only while it is current
- A tool a variant registers after loading (at `session_start`) reaches `pi` as it is

<a id="interface-default"></a>

**`default`** · `packages/agent-factory/src/pi/factory-agent.ts:142-201` · function · ×0 files · ×0 uses

```ts
export default async function (pi: ExtensionAPI)
```
