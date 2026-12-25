# `packages/agent-factory/src/pi/brainstorm-session.ts`

Gives a supervisor session its brainstorm tool and tells it what changed in its brainstorm records

A brainstorm is the set of records (such as ideas, decisions, plans, specifications) a user and a supervisor agent write together before the factory builds. The user can edit those records in other views, so the supervisor would otherwise work on outdated ones. Once a session opened a brainstorm, it gets the tool to read and write the records, and a digest of the changes when there are any: a Pi session at the start of a user turn, a supervisor thread at the head of a tool answer; writing an approved plan or specification through the tool starts the plan, unless it waits for other plans.

Consumes:
- The mark that `brainstorm.open` leaves for a session, with the repository and the log positions at that time
- The brainstorm record logs of the repository, with each action's author
- The supervisor binding of a thread session, whose `seen` holds the log positions already told

Provides:
- The supervisor's brainstorm tool, for Pi sessions and for supervisor threads
- The digest of a Pi session's turn as a message, and that of a supervisor thread for the head of a tool answer
- The start of an approved plan after a write, with its outcome, or what the plan waits for, appended to the tool's answer

Invariants:
- Only records whose `sessions` names this session appear in its digest; the tool's own reads still see every record
- A told digest moves the read position over other sessions' changes too, so they are not shown later; a Pi turn without a digest leaves the position where it was
- An edit of a specification whose wave takes no new goal, or that moves one with a wave to another plan name, is refused before anything is written

State:
- Pi session: positions read live in the details of the last `brainstorm-diff` message on the branch, so they survive a reload
- Thread: positions read live in the binding file's `seen`

Facts:
- All supervisor sessions write as `supervisor`, so another supervisor session's write to a thread's record is hidden from that thread as if it were its own
- The supervisor's writes are recognised by author in the log, not by tool results, because a codemode script can call the tool
- A plan that fails to start leaves the record written; the failure is only text in the answer
- A digest that shows nothing still advances a thread's positions, so later reads scan only new actions
- A mark without stored positions sets them on its first turn and sends no history
- User changes are shown as one-line excerpts, the factory's own writes only as counts per plan, to keep each turn small

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](cards-tui.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BRAINSTORM_DIFF`](#interface-BRAINSTORM_DIFF) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pi/brainstorm-session.ts:31` |
| [`BRAINSTORM_TOOL`](#interface-BRAINSTORM_TOOL) | constant | ×1 | ×2 |  | `packages/agent-factory/src/pi/brainstorm-session.ts:32` |
| [`brainstormDiffMessage`](#interface-brainstormDiffMessage) | function | ×1 | ×1 | The marked brainstorm's turn diff for its supervisor. | `packages/agent-factory/src/pi/brainstorm-session.ts:211-223` |
| [`registerBrainstormTools`](#interface-registerBrainstormTools) | function | ×1 | ×2 | Once `origin` is marked, open its brainstorm and register the supervisor's brainstorm tool, once per extension. | `packages/agent-factory/src/pi/brainstorm-session.ts:63-70` |
| [`supervisorBrainstormTool`](#interface-supervisorBrainstormTool) | function | ×1 | ×2 | The supervisor's brainstorm tool of `brainstorm` for session `origin`, with its plan approval. | `packages/agent-factory/src/pi/brainstorm-session.ts:73-75` |
| [`threadSupervisorDigest`](#interface-threadSupervisorDigest) | function | ×1 | ×1 | What changed in the brainstorm records of the bound supervisor thread `session` since it was last told; null when… | `packages/agent-factory/src/pi/brainstorm-session.ts:229-252` |
| [`BrainstormTool`](#interface-BrainstormTool) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/brainstorm-session.ts:77` |
| [`BranchEntry`](#interface-BranchEntry) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/brainstorm-session.ts:34` |
| [`supervisorDiffs`](#interface-supervisorDiffs) | function | ×0 | ×0 | The supervisor's view of each brainstorm log's changes since the seqs `seen` to the records of session `origin`, with… | `packages/agent-factory/src/pi/brainstorm-session.ts:162-208` |

<a id="interface-BRAINSTORM_DIFF"></a>

**`BRAINSTORM_DIFF`** · `packages/agent-factory/src/pi/brainstorm-session.ts:31` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF
```

<a id="interface-BRAINSTORM_TOOL"></a>

**`BRAINSTORM_TOOL`** · `packages/agent-factory/src/pi/brainstorm-session.ts:32` · constant · ×1 files · ×2 uses

```ts
export const BRAINSTORM_TOOL
```

<a id="interface-brainstormDiffMessage"></a>

**`brainstormDiffMessage`** · `packages/agent-factory/src/pi/brainstorm-session.ts:211-223` · function · ×1 files · ×1 uses

```ts
export async function brainstormDiffMessage(origin: string, branch: Iterable<BranchEntry>)
```

The marked brainstorm's turn diff for its supervisor.

<a id="interface-registerBrainstormTools"></a>

**`registerBrainstormTools`** · `packages/agent-factory/src/pi/brainstorm-session.ts:63-70` · function · ×1 files · ×2 uses

```ts
export async function registerBrainstormTools(pi: ExtensionAPI, origin: string): Promise<void>
```

Once `origin` is marked, open its brainstorm and register the supervisor's brainstorm tool, once per extension.

<a id="interface-supervisorBrainstormTool"></a>

**`supervisorBrainstormTool`** · `packages/agent-factory/src/pi/brainstorm-session.ts:73-75` · function · ×1 files · ×2 uses

```ts
export function supervisorBrainstormTool(brainstorm: Brainstorm, origin: string): BrainstormTool
```

The supervisor's brainstorm tool of `brainstorm` for session `origin`, with its plan approval.

<a id="interface-threadSupervisorDigest"></a>

**`threadSupervisorDigest`** · `packages/agent-factory/src/pi/brainstorm-session.ts:229-252` · function · ×1 files · ×1 uses

```ts
export async function threadSupervisorDigest(session: string): Promise<{ text: string; tell(): Promise<void> } | null>
```

What changed in the brainstorm records of the bound supervisor thread `session` since it was last told; null when
nothing did, or the session is unbound or opened no brainstorm. `tell` records the seqs read as the binding's `seen`.

<a id="interface-BrainstormTool"></a>

**`BrainstormTool`** · `packages/agent-factory/src/pi/brainstorm-session.ts:77` · type · ×0 files · ×0 uses

```ts
export type BrainstormTool
```

<a id="interface-BranchEntry"></a>

**`BranchEntry`** · `packages/agent-factory/src/pi/brainstorm-session.ts:34` · type · ×0 files · ×0 uses

```ts
export type BranchEntry
```

<a id="interface-supervisorDiffs"></a>

**`supervisorDiffs`** · `packages/agent-factory/src/pi/brainstorm-session.ts:162-208` · function · ×0 files · ×0 uses

```ts
export async function supervisorDiffs(
  brainstorm: Brainstorm,
  origin: string,
  seen: Record<string, number>,
  showsOwnWrites: boolean,
): Promise<{ text: string; logs: Record<string, LogRange> }>
```

The supervisor's view of each brainstorm log's changes since the seqs `seen` to the records of session `origin`, with
the seq range read per log; the range spans every action, so other records' changes are passed over for good.
`showsOwnWrites`: the supervisor's writes as one line each, else not at all.
