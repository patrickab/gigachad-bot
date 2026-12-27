# `packages/agent-factory/src/actions/actions-brainstorm.ts`

Actions to read, edit and open a repository's brainstorm: its ideas, questions, decisions, plans and specifications

User interfaces read and change the brainstorm through these actions in the user's name, and a session opens it to work on it. Writing an approved plan or specification here also starts the plan's waves, unless its architect has yet to write the contracts, and changed links between goals take effect in the same call. It also builds the notice telling a session that the architect turn it started has ended.

Consumes:
- The brainstorm store of the repository's primary checkout
- The calling session's id, which becomes the owner of an added record
- Plan views, for the state of the latest architect turn

Provides:
- The brainstorm answer: every log, the graph of records, waves and tasks, and the work graph of what each plan, wave and task waits for
- User writes that also run the approval of a written plan or specification and act on changed links; `notes` in the answer says which code of a removed link still lands with the plan
- A quiet notice for a finished architect turn, one that needs an answer for a failed one
- Help on the links of specifications: what `after` holds, when it can be edited and which links are refused
- A slim brainstorm answer without long texts and without what hangs under ended plans, and the details action that answers those by id

Invariants:
- Reading and calling have no view, because they act under the user's name and must never be offered to an agent
- A write or an opening without a calling session is refused

Facts:
- `started` is null after a purge or a write of another record; a write of a plan not approved answers empty lists
- When an approved plan cannot start, the call fails but the written item stays written
- No notice is made for an architect turn that still runs or has no originating session
- Opening creates the store when it is missing; reading answers not_found instead
- The working directory of a call says nothing about its session: where an approved plan lands is found by the session's id (`brainstorm-session.ts`)
- Details asked for texts alone read only the logs; ended plans asked for build the whole graph
- Details leave out an id that is unknown or names no ended plan instead of refusing it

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

- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BRAINSTORM`](#interface-BRAINSTORM) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/actions-brainstorm.ts:52-189` |

<a id="interface-BRAINSTORM"></a>

**`BRAINSTORM`** · `packages/agent-factory/src/actions/actions-brainstorm.ts:52-189` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM
```
