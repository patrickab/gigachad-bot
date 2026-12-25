# `packages/agent-factory/src/pi/thread-shell.ts`

Guards the shell of a read-only agent's engine thread and hands its commands the agent's values.

A thread's Pi does not load the factory's own extension, so this small one puts the same read-only guard on Pi's `bash`. It is loaded first, so the guard judges the command the model wrote before another extension rewrites it.

Consumes:
- The thread record of the session, read from the factory home linked into the thread's agent dir at each `bash` call
- The guard of `read-only-bash.ts`

Provides:
- The refusal of a writing `bash` command in a reading role's thread
- The agent values and the assignment variable in the environment of the thread's commands, which `factory borrow` reads
- The name of the assignment variable

Facts:
- It loads for read-only roles with a shell only: a coder or documenter thread's commands get no agent values

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/base/thread-record.ts`](../base/thread-record.ts.md)
- [`packages/agent-factory/src/pi/read-only-bash.ts`](read-only-bash.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ASSIGNMENT_ENV`](#interface-ASSIGNMENT_ENV) | constant | ×3 | ×7 | Set only in the environment of a factory agent's commands: the absolute path of the assignment file. | `packages/agent-factory/src/pi/thread-shell.ts:15` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/agent-factory/src/pi/thread-shell.ts:17-27` |

<a id="interface-ASSIGNMENT_ENV"></a>

**`ASSIGNMENT_ENV`** · `packages/agent-factory/src/pi/thread-shell.ts:15` · constant · ×3 files · ×7 uses

```ts
export const ASSIGNMENT_ENV
```

Set only in the environment of a factory agent's commands: the absolute path of the assignment file.

<a id="interface-default"></a>

**`default`** · `packages/agent-factory/src/pi/thread-shell.ts:17-27` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI)
```
