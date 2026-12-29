# `packages/agent-factory/src/base/thread-record.ts`

Says where an engine thread's record file lies and which environment variable points an agent's commands to it.

The record's writer, its readers and the shell of a reading thread share these two definitions. It is kept tiny because every start of that shell pays for its imports.

Provides:
- The variable name `FACTORY_PI_SLOT_ASSIGNMENT`, set only for a factory agent's commands
- The record path `<factory home>/threads/<session>.json`

Facts:
- Keep its imports minimal

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imported by

- [`packages/agent-factory/src/agent-call.ts`](../agent-call.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](../agents/explainers.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/thread-shell.ts`](../pi/thread-shell.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ASSIGNMENT_ENV`](#interface-ASSIGNMENT_ENV) | constant | ×5 | ×9 | Set only in the environment of a factory agent's commands: the absolute path of the assignment file. | `packages/agent-factory/src/base/thread-record.ts:9` |
| [`threadRecordIn`](#interface-threadRecordIn) | constant | ×2 | ×2 |  | `packages/agent-factory/src/base/thread-record.ts:11` |

<a id="interface-ASSIGNMENT_ENV"></a>

**`ASSIGNMENT_ENV`** · `packages/agent-factory/src/base/thread-record.ts:9` · constant · ×5 files · ×9 uses

```ts
export const ASSIGNMENT_ENV
```

Set only in the environment of a factory agent's commands: the absolute path of the assignment file.

<a id="interface-threadRecordIn"></a>

**`threadRecordIn`** · `packages/agent-factory/src/base/thread-record.ts:11` · constant · ×2 files · ×2 uses

```ts
export const threadRecordIn
```
