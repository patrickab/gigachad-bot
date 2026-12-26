# `packages/agent-factory/src/pi/map-tools.ts`

Offers a Pi session the tools that read and write the repository's map.

The tools themselves are defined with the factory's actions, which agent threads use too. This registers them in Pi: reading and writing for a task's session, reading alone for a supervisor's.

Consumes:
- The map tools' specifications
- From its caller: the store, commit, author, plan and session, asked at every call

Provides:
- `map_read` and `map_write` for a task's Pi session
- A supervisor's read-only `map_read` on its checkout at HEAD, which can register hidden

Facts:
- A thrown error of a tool is turned into an error result naming the tool

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerSupervisorMapRead`](#interface-registerSupervisorMapRead) | function | ×2 | ×2 | A supervisor session's read-only `map_read`: the repository its cwd is a checkout of, at HEAD. | `packages/agent-factory/src/pi/map-tools.ts:50-52` |
| [`registerMapTools`](#interface-registerMapTools) | function | ×1 | ×1 | Registers the map tools `names`; `context` is asked at every call. | `packages/agent-factory/src/pi/map-tools.ts:43-45` |

<a id="interface-registerSupervisorMapRead"></a>

**`registerSupervisorMapRead`** · `packages/agent-factory/src/pi/map-tools.ts:50-52` · function · ×2 files · ×2 uses

```ts
export function registerSupervisorMapRead(pi: ExtensionAPI, exposure: ToolExposure = "direct"): void
```

A supervisor session's read-only `map_read`: the repository its cwd is a checkout of, at HEAD.

<a id="interface-registerMapTools"></a>

**`registerMapTools`** · `packages/agent-factory/src/pi/map-tools.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function registerMapTools(pi: ExtensionAPI, names: readonly MapToolName[], context: MapContextOf): void
```

Registers the map tools `names`; `context` is asked at every call.
