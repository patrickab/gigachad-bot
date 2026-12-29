# `packages/agent-factory/src/task/hand-over-text.ts`

Reads a coder's handed-over result from the task log, writes it as Markdown and tells whether something is open.

Consumes:
- The `factory-hand-over` entry of a task's log and the `coder_done` contract

Provides:
- The stored hand-over of a session entry, its Markdown with a heading per filled field, and whether open points, unfinished work or unfixed findings remain

Invariants:
- What is open stands first in the text, since a reader that cuts a long text keeps its beginning

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/src/task/task-views.ts`](task-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handOverText`](#interface-handOverText) | function | ×1 | ×2 | The hand-over as Markdown. What is open stands first: a reader that cuts a long text keeps its beginning. | `packages/agent-factory/src/task/hand-over-text.ts:32-45` |
| [`leavesSomethingOpen`](#interface-leavesSomethingOpen) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/hand-over-text.ts:19-21` |
| [`storedHandOver`](#interface-storedHandOver) | function | ×1 | ×2 | The hand-over a session entry holds, null for any other entry. | `packages/agent-factory/src/task/hand-over-text.ts:12-15` |

<a id="interface-handOverText"></a>

**`handOverText`** · `packages/agent-factory/src/task/hand-over-text.ts:32-45` · function · ×1 files · ×2 uses

```ts
export function handOverText({ done, found = [], answers = [], deviations = [], not_verified = [], open_points, findings = [], unfinished }: CoderDone): string
```

The hand-over as Markdown. What is open stands first: a reader that cuts a long text keeps its beginning.

<a id="interface-leavesSomethingOpen"></a>

**`leavesSomethingOpen`** · `packages/agent-factory/src/task/hand-over-text.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function leavesSomethingOpen({ open_points, unfinished, findings = [] }: CoderDone): boolean
```

<a id="interface-storedHandOver"></a>

**`storedHandOver`** · `packages/agent-factory/src/task/hand-over-text.ts:12-15` · function · ×1 files · ×2 uses

```ts
export function storedHandOver(entry: Record<string, unknown>): CoderDone | null
```

The hand-over a session entry holds, null for any other entry.
