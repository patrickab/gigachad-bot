# `packages/agent-factory/src/actions/actions-brainstorm.ts`

Actions to read, edit and open a repository's brainstorm: its ideas, questions, decisions, plans and specifications

User interfaces read and change the brainstorm through these actions in the user's name, and a session opens it to work on it. Writing an approved plan or specification here also starts the plan's waves, unless the plan waits for others or its architect has yet to write the contracts. It also builds the notice telling a session that the architect turn it started has ended.

Consumes:
- The brainstorm store of the repository's primary checkout
- The calling session's id, which becomes the owner of an added record
- Plan views, for the state of the latest architect turn

Provides:
- The brainstorm answer: every log, the graph of records, waves and tasks, and the work graph of what each plan, wave and task waits for
- User writes that also run the approval of a written plan or specification
- A quiet notice for a finished architect turn, one that needs an answer for a failed one

Invariants:
- Reading and calling have no view, because they act under the user's name and must never be offered to an agent
- A write or an opening without a calling session is refused

Facts:
- An approved plan that waits for others answers `started: null`, as a purge or a write of another record does; a write of a plan not approved answers empty lists
- When an approved plan cannot start, the call fails but the written item stays written
- No notice is made for an architect turn that still runs or has no originating session
- Opening creates the store when it is missing; reading answers not_found instead

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/brainstorm-settled.ts`](../views/brainstorm-settled.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BRAINSTORM`](#interface-BRAINSTORM) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/actions-brainstorm.ts:50-155` |

<a id="interface-BRAINSTORM"></a>

**`BRAINSTORM`** · `packages/agent-factory/src/actions/actions-brainstorm.ts:50-155` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM
```
