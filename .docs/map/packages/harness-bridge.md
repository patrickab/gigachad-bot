# `packages/harness-bridge`

Package through which apps configure, run and follow coding agents without depending on one agent program.

gigachad-bot and the agent factory both run their agents through it. Its interface says what an operation means, and an adapter per agent program (a harness, today Pi) decides how it is done, so callers do not depend on the program behind it. It also works out an agent's setup from layered settings, runs reusable agent roles and lets an app offer its own tools to agents.

## Boundaries

- Consumers are to import only this package's contract, nothing of an engine
- completion-bridge and harness-bridge never import each other
- It has no dependency on Pi's npm package: it runs the installed `pi` program

## Where to change

- Change the interface apps call: read the adapter principle first: `packages/harness-bridge/README.md`, `packages/harness-bridge/src/conformance`, `packages/harness-bridge/src/contract.ts`
- Move to a new Pi version, or replace part of the engine with a Pi feature: `packages/harness-bridge/docs`, `packages/harness-bridge/src/pi`
- Change how global, role, project and thread settings combine: `packages/harness-bridge/src/places`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`docs/`](harness-bridge/docs.md)                  | Background reading on harness-bridge's Pi engine: why it is built as it is and which Pi behaviour it depends on. |
| [`src/`](harness-bridge/src.md)                    | Lets applications configure, run and follow coding agents through one interface, whichever agent program does the work. |
| [`.gitignore`](harness-bridge/.gitignore.md)       | Keeps the installed dependencies of the harness-bridge package out of git. |
| [`AGENTS.md`](harness-bridge/AGENTS.md.md)         | Rules for coding agents that change harness-bridge, the layer between the apps and the agent engine. |
| [`README.md`](harness-bridge/README.md.md)         | Manual of harness-bridge: how apps run agents through it, configure roles and places, and serve tools to agents. |
| [`package.json`](harness-bridge/package.json.md)   | Package manifest of harness-bridge: its four public entries, check scripts and dependencies. |
| [`tsconfig.json`](harness-bridge/tsconfig.json.md) | TypeScript settings for type-checking harness-bridge's source and tests. |

## Imported by

- [`packages/agent-factory/src/task/`](agent-factory/src/task.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stopService`](harness-bridge/src/pi/client.ts.md#interface-stopService) | function | ×1 | ×1 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. | `packages/harness-bridge/src/pi/client.ts:179-190` |

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:179-190` · function · ×1 files · ×1 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
