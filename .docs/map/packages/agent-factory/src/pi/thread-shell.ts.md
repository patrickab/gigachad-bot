# `packages/agent-factory/src/pi/thread-shell.ts`

Guards the shell of a read-only agent's engine thread and hands its commands the agent's values.

A thread's Pi does not load the factory's own extension, so this small one refuses a writing command of Pi's `bash`. It is loaded first, so the guard judges the command the model wrote before another extension rewrites it.

Consumes:
- The thread record of the session, read from the factory home linked into the thread's agent dir at each `bash` call
- The read-only guard's judgement of a command

Provides:
- The refusal of a writing `bash` command in a reading role's thread
- The agent values and the assignment variable in the environment of the thread's commands, which `factory borrow` reads

Facts:
- It loads for read-only roles with a shell only: a coder or documenter thread's commands get no agent values

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/base/read-only-bash.ts`](../base/read-only-bash.ts.md)
- [`packages/agent-factory/src/base/thread-record.ts`](../base/thread-record.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/agent-factory/src/pi/thread-shell.ts:15-26` |

<a id="interface-default"></a>

**`default`** · `packages/agent-factory/src/pi/thread-shell.ts:15-26` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI)
```
