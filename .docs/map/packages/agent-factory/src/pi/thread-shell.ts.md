# `packages/agent-factory/src/pi/thread-shell.ts`

Hands the shell commands of a read-only agent's engine thread the agent's values.

A thread's Pi does not load the factory's own extension, so this small one puts the values of the thread's record into the environment before each `bash` call. It is loaded ahead of the configured extensions, whose `bash` handlers then already see them.

Consumes:
- The thread record of the session, read from the factory home linked into the thread's agent dir at each `bash` call

Provides:
- The agent values and the assignment variable in the environment of the thread's commands, which `factory borrow` reads

Facts:
- It loads for read-only roles with a shell only: a coder or documenter thread's commands get no agent values
- It refuses no command: that a reading role writes nothing rests on its prompt and on the put-back of its folder

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/base/thread-record.ts`](../base/thread-record.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/agent-factory/src/pi/thread-shell.ts:13-22` |

<a id="interface-default"></a>

**`default`** · `packages/agent-factory/src/pi/thread-shell.ts:13-22` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI)
```
