# `packages/agent-factory/src/pi/map-tools.ts`

Offers a Pi session the tools that read and write the repository's map.

The tools themselves are defined with the factory's actions, which agent threads use too. This registers them in Pi: reading and writing for a task's session, reading alone for a supervisor's.

Consumes:
- The map tools' specifications
- From its caller: the store, commit, author, plan and session, asked at every call

Provides:
- `map_read` and `map_write` for a task's Pi session
- A supervisor's read-only `map_read` on its checkout at HEAD

Facts:
- A thrown error of a tool is turned into an error result naming the tool
- Importing it loads the repository map's package, so a supervisor session imports it only once the user asks for the factory; until then a hidden stand-in of `supervisor-session.ts` holds the name

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerMapTools`](#interface-registerMapTools) | function | ×1 | ×1 | Registers the map tools `names`; `context` is asked at every call. | `packages/agent-factory/src/pi/map-tools.ts:44-46` |
| [`registerSupervisorMapRead`](#interface-registerSupervisorMapRead) | function | ×0 | ×0 | A supervisor session's read-only `map_read`: the repository its cwd is a checkout of, at HEAD. | `packages/agent-factory/src/pi/map-tools.ts:51-53` |

<a id="interface-registerMapTools"></a>

**`registerMapTools`** · `packages/agent-factory/src/pi/map-tools.ts:44-46` · function · ×1 files · ×1 uses

```ts
export function registerMapTools(pi: ExtensionAPI, names: readonly MapToolName[], context: MapContextOf): void
```

Registers the map tools `names`; `context` is asked at every call.

<a id="interface-registerSupervisorMapRead"></a>

**`registerSupervisorMapRead`** · `packages/agent-factory/src/pi/map-tools.ts:51-53` · function · ×0 files · ×0 uses

```ts
export function registerSupervisorMapRead(pi: ExtensionAPI): void
```

A supervisor session's read-only `map_read`: the repository its cwd is a checkout of, at HEAD.
