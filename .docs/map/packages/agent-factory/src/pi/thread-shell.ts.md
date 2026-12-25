# `packages/agent-factory/src/pi/thread-shell.ts`

The shell of a reading role's engine thread (contract factory-thread-agents): the extension its Pi loads ahead of the…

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
