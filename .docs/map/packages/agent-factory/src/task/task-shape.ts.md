# `packages/agent-factory/src/task/task-shape.ts`

Defines, validates and renders what a task asks for: one text, or change, contracts and tests.

Architects, orchestrators and supervisors all write tasks, and coders, reviewers and views all read them. This file is the one definition of a task's body, so the tasks agents write for a wave are checked the same way and their text is rendered by one function.

Consumes:
- Raw task objects from actions and tools

Provides:
- A normalised task body or an `invalid` error that names the offending field
- The markdown text that coder, reviewer and views read
- The schema properties with the instructions agents see when they write a task
- The test files a task names, used to check that the change contains them

Invariants:
- A task has either `request` or `change`, never both; `tests` is required with `change`, an empty list meaning no test
- `contracts` and `tests` are refused in a task with `request`
- A test of kind `ui` is never returned as a test file: its `file` is the view's source, checked by the reviewer in the preview

Facts:
- The schema alone does not enforce the rules across fields; a writer that skips `checkTaskBody` can store an invalid task
- An `acceptance` test's file is removed when the wave lands, if the wave added it; it stays through the task's own merge into the wave's branch. A `lasting` one stays in the repository

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](../wave/wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`taskMarkdown`](#interface-taskMarkdown) | function | ×4 | ×7 | The task's text as markdown: what its coder, its reviewer and every view read. | `packages/agent-factory/src/task/task-shape.ts:106-116` |
| [`StructuredBody`](#interface-StructuredBody) | type | ×2 | ×2 | A task as fields, as stored: every list present. | `packages/agent-factory/src/task/task-shape.ts:23-27` |
| [`TASK_BODY_PROPERTIES`](#interface-TASK_BODY_PROPERTIES) | constant | ×2 | ×2 | pi-schema properties of a task's body, shared by every action and tool that writes a task. | `packages/agent-factory/src/task/task-shape.ts:121-140` |
| [`checkTaskBody`](#interface-checkTaskBody) | function | ×2 | ×2 | The body of `raw` checked and normalised; `where` starts every error (e.g. "tasks[0]"). | `packages/agent-factory/src/task/task-shape.ts:77-94` |
| [`testFiles`](#interface-testFiles) | function | ×2 | ×2 | The repository paths of the test files `task` names under `kinds`, each once; none for a text task or a `ui` test. | `packages/agent-factory/src/task/task-shape.ts:34-39` |
| [`ContractRef`](#interface-ContractRef) | type | ×1 | ×2 | What the task builds against: a contract of the plan, or one fact of it. | `packages/agent-factory/src/task/task-shape.ts:19` |
| [`TaskBody`](#interface-TaskBody) | type | ×1 | ×2 |  | `packages/agent-factory/src/task/task-shape.ts:28` |
| [`TextBody`](#interface-TextBody) | type | ×1 | ×1 | A task as one text: the supervisor's, the reviewer's fix, the factory's own (conflict, minors). | `packages/agent-factory/src/task/task-shape.ts:21` |
| [`TEST_KINDS`](#interface-TEST_KINDS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/task-shape.ts:14` |
| [`TaskTest`](#interface-TaskTest) | type | ×0 | ×0 | One test the task asks for. | `packages/agent-factory/src/task/task-shape.ts:17` |
| [`TestKind`](#interface-TestKind) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/task-shape.ts:15` |

<a id="interface-taskMarkdown"></a>

**`taskMarkdown`** · `packages/agent-factory/src/task/task-shape.ts:106-116` · function · ×4 files · ×7 uses

```ts
export function taskMarkdown(task: TaskBody & { files?: readonly string[] }): string
```

The task's text as markdown: what its coder, its reviewer and every view read.

<a id="interface-StructuredBody"></a>

**`StructuredBody`** · `packages/agent-factory/src/task/task-shape.ts:23-27` · type · ×2 files · ×2 uses

```ts
export type StructuredBody
```

A task as fields, as stored: every list present.

<a id="interface-TASK_BODY_PROPERTIES"></a>

**`TASK_BODY_PROPERTIES`** · `packages/agent-factory/src/task/task-shape.ts:121-140` · constant · ×2 files · ×2 uses

```ts
export const TASK_BODY_PROPERTIES
```

pi-schema properties of a task's body, shared by every action and tool that writes a task.

<a id="interface-checkTaskBody"></a>

**`checkTaskBody`** · `packages/agent-factory/src/task/task-shape.ts:77-94` · function · ×2 files · ×2 uses

```ts
export function checkTaskBody(raw: Record<string, unknown>, where: string): TaskBody
```

The body of `raw` checked and normalised; `where` starts every error (e.g. "tasks[0]").

<a id="interface-testFiles"></a>

**`testFiles`** · `packages/agent-factory/src/task/task-shape.ts:34-39` · function · ×2 files · ×2 uses

```ts
export function testFiles(task: TaskBody, kinds: readonly TestKind[] = FILE_TEST_KINDS): string[]
```

The repository paths of the test files `task` names under `kinds`, each once; none for a text task or a `ui` test.

<a id="interface-ContractRef"></a>

**`ContractRef`** · `packages/agent-factory/src/task/task-shape.ts:19` · type · ×1 files · ×2 uses

```ts
export type ContractRef
```

What the task builds against: a contract of the plan, or one fact of it.

<a id="interface-TaskBody"></a>

**`TaskBody`** · `packages/agent-factory/src/task/task-shape.ts:28` · type · ×1 files · ×2 uses

```ts
export type TaskBody
```

<a id="interface-TextBody"></a>

**`TextBody`** · `packages/agent-factory/src/task/task-shape.ts:21` · type · ×1 files · ×1 uses

```ts
export type TextBody
```

A task as one text: the supervisor's, the reviewer's fix, the factory's own (conflict, minors).

<a id="interface-TEST_KINDS"></a>

**`TEST_KINDS`** · `packages/agent-factory/src/task/task-shape.ts:14` · constant · ×0 files · ×0 uses

```ts
export const TEST_KINDS
```

<a id="interface-TaskTest"></a>

**`TaskTest`** · `packages/agent-factory/src/task/task-shape.ts:17` · type · ×0 files · ×0 uses

```ts
export type TaskTest
```

One test the task asks for.

<a id="interface-TestKind"></a>

**`TestKind`** · `packages/agent-factory/src/task/task-shape.ts:15` · type · ×0 files · ×0 uses

```ts
export type TestKind
```
