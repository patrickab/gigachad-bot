# `packages/harness-bridge/src`

Lets applications configure, run and follow coding agents through one interface, whichever agent program does the work.

gigachad-bot and agent-factory use this library so that their code does not have to know how a particular agent program (a harness, such as Pi) works. They still name Pi to connect and as the harness their agents run on by default for agent-factory, which runs all its agents as threads of this library's engine. The operations and events not every harness offers are named capabilities that callers can check first; a built-in tool or extra setting a harness cannot apply has none, and an agent definition holding it is refused.

`contract.ts` defines the engine operations, and `pi/` implements them for Pi in a background service that outlives the calling program, unless that program is a systemd unit whose stop ends every process of the unit. For a thread's setup, `places/` merges global, role, project and per-thread settings into one agent definition and completes its Pi settings for the engine; `roles/` runs a reusable agent description as a session and returns its result. During a session the agent calls the application's own tools through the server in `tools/`. `conformance/` tests an engine against a large part of what the contract's comments promise. `schema/` passes Pi's schema library on to consumers whose own code is to name no Pi package.

## Boundaries

- The main entry exports no engine code, apart from the Pi extras, their completion and the lookup of Pi's agent directory; the Pi engine, tool server and conformance kit have entries of their own
- The contract stays free of engine specifics, except for the Pi settings type and its path checks

## Where to change

- Add or change an operation every engine offers: `packages/harness-bridge/src/conformance`, `packages/harness-bridge/src/contract.ts`, `packages/harness-bridge/src/pi`
- Support another agent program: `packages/harness-bridge/src/conformance`, `packages/harness-bridge/src/contract.ts`
- Change which setting wins when several sources set it: `packages/harness-bridge/src/places`
- Correct the token figures shown for an agent's context window: `packages/harness-bridge/src/contextBreakdown.ts`

## Parent

- [`packages/harness-bridge/`](../harness-bridge.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`conformance/`](src/conformance.md)                | Shared test kit that every engine adapter must pass to prove it runs coding agents as harness-bridge promises. |
| [`pi/`](src/pi.md)                                  | The Pi adapter of harness-bridge: lets a program run, follow and read sessions of the Pi coding agent. |
| [`places/`](src/places.md)                          | Works out an agent thread's full setup by merging global, role, project and per-thread settings. |
| [`roles/`](src/roles.md)                            | Loads reusable agent descriptions (roles) from files and runs them as agent sessions that return a result. |
| [`schema/`](src/schema.md)                          | ? |
| [`skills/`](src/skills.md)                          | Looks up the user's personal skills on disk, so a person can list them and call one by name. |
| [`tools/`](src/tools.md)                            | The tool server kit: lets a program offer its own tools to agent threads of any harness over local HTTP. |
| [`contextBreakdown.ts`](src/contextBreakdown.ts.md) | Works out what fills an agent's context window: prompt, context files, tools, skills and conversation, in tokens. |
| [`contract.ts`](src/contract.ts.md)                 | Defines the engine contract: every operation, data type and error apps use to run and follow agent sessions. |
| [`index.ts`](src/index.ts.md)                       | Main entry of harness-bridge: what apps import to describe, configure and run agents, without any engine. |
| [`values.ts`](src/values.ts.md)                     | Small shared helpers of harness-bridge: checking plain objects, lenient JSON parsing and paging through lists. |

## Entry points

- [`packages/harness-bridge/src/index.ts`](src/index.ts.md) — Main entry of the package: the engine contract with the role, place and skill API

## Imported by

- [`packages/agent-factory/scripts/`](../agent-factory/scripts.md)
- [`packages/agent-factory/src/base/`](../agent-factory/src/base.md)
- [`packages/agent-factory/src/scenarios/`](../agent-factory/src/scenarios.md)
- [`src/frontend/lib/domain/`](../../src/frontend/lib/domain.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stopService`](src/pi/client.ts.md#interface-stopService) | function | ×3 | ×3 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. A service that is… | `packages/harness-bridge/src/pi/client.ts:253-264` |

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:253-264` · function · ×3 files · ×3 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
A service that is already stopping is not waited for: its process may still use `stateDir` afterwards.
