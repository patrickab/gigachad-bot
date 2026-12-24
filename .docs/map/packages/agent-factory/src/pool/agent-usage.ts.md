# `packages/agent-factory/src/pool/agent-usage.ts`

Measures one agent launch: its `agent_usage` readings and the marker by which the machine sampler counts it.

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/control-group.ts`](../base/control-group.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pool/pi-slot-host-runner.ts`](pi-slot-host-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentMeasurement`](#interface-AgentMeasurement) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pool/agent-usage.ts:15-20` |
| [`measureAgent`](#interface-measureAgent) | function | ×1 | ×1 | Measures the launch of `session` from now on, in `group` (null: its processes cannot be told apart from others). | `packages/agent-factory/src/pool/agent-usage.ts:86-107` |
| [`ownRunnerGroup`](#interface-ownRunnerGroup) | function | ×0 | ×0 | `group` when it is the runner `pid`'s own, in whatever slice; null when the runner started without a scope and so… | `packages/agent-factory/src/pool/agent-usage.ts:32-35` |
| [`runningMarker`](#interface-runningMarker) | constant | ×0 | ×0 | Holds the pid of the process that measures the launch of `session`, while it does. | `packages/agent-factory/src/pool/agent-usage.ts:26` |

<a id="interface-AgentMeasurement"></a>

**`AgentMeasurement`** · `packages/agent-factory/src/pool/agent-usage.ts:15-20` · interface · ×1 files · ×1 uses

```ts
export interface AgentMeasurement
```

<a id="interface-measureAgent"></a>

**`measureAgent`** · `packages/agent-factory/src/pool/agent-usage.ts:86-107` · function · ×1 files · ×1 uses

```ts
export function measureAgent(session: string, group: string | null = ownRunnerGroup()): AgentMeasurement
```

Measures the launch of `session` from now on, in `group` (null: its processes cannot be told apart from others).

<a id="interface-ownRunnerGroup"></a>

**`ownRunnerGroup`** · `packages/agent-factory/src/pool/agent-usage.ts:32-35` · function · ×0 files · ×0 uses

```ts
export function ownRunnerGroup(group = ownControlGroup(), pid = process.pid): string | null
```

`group` when it is the runner `pid`'s own, in whatever slice; null when the runner started without a scope and so
shares its caller's. `systemd-run --scope` names the scope after its pid (`run-p<pid>-i<id>.scope`), then execs the runner.

<a id="interface-runningMarker"></a>

**`runningMarker`** · `packages/agent-factory/src/pool/agent-usage.ts:26` · constant · ×0 files · ×0 uses

```ts
export const runningMarker
```

Holds the pid of the process that measures the launch of `session`, while it does.
