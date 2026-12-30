# `packages/agent-factory/src/actions/actions-brainstorm.ts`

Actions to read, edit and open a repository's brainstorm: its ideas, questions, decisions, plans and specifications

User interfaces read and change the brainstorm through these actions in the user's name, and a session opens it to work on it. Writing an approved plan or specification here also starts the plan's waves, and changed links between goals take effect in the same call. It also builds the notice telling a session that the architect turn run for it has ended.

Consumes:
- The brainstorm store of the repository's primary checkout
- The calling session's id, which becomes the owner of an added record and decides the branch an approved plan lands on
- Plan views, for the state, proposals and goal conflicts of the latest architect turn

Provides:
- The brainstorm answer: every log, the graph of records, waves and tasks, and the work graph of what each plan, wave and task waits for
- With `foldEnded` the same answer without what hangs under ended plans, and `brainstorm.details`, which answers those parts by plan id
- User writes that also run the approval of a written plan or specification and act on changed links
- Writing the message of a plan's landing commit (`commit_title` and `commit_body`), also once the plan started; a plan that waited for it then lands by itself
- The opening of the brainstorm for a session, creating the store when missing
- The architect's notice: quiet for a done turn, with its proposals and goal conflicts, and needing an answer for a goal conflict or any other end

Invariants:
- `brainstorm.get`, `brainstorm.details` and `brainstorm.call` have no view, so no agent is offered them: the call writes under the user's name

Facts:
- The help of `brainstorm.call` is where the fields of each record, what a link holds back and every refusal are spelled out
- `brainstorm.call` imports the approval, link-change and session modules inside its run: `brainstorm.get` starts a process each time and needs none of them
- `brainstorm.get` and `brainstorm.details` both build the whole answer, graph included, and only then cut it
- No notice is made for an architect turn that still runs or has no originating session
- `brainstorm.call` and `brainstorm.open` are refused without a calling session

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](brainstorm-session.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](../plan/link-changes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/brainstorm-settled.ts`](../views/brainstorm-settled.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BRAINSTORM`](#interface-BRAINSTORM) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-brainstorm.ts:63-203` |

<a id="interface-BRAINSTORM"></a>

**`BRAINSTORM`** · `packages/agent-factory/src/actions/actions-brainstorm.ts:63-203` · constant · ×0 files · ×0 uses

```ts
export const BRAINSTORM
```
