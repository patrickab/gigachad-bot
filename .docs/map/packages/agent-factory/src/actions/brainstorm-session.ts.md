# `packages/agent-factory/src/actions/brainstorm-session.ts`

The repository's brainstorm inside a factory session: a Pi session that holds no task and whose origin (session id) is…

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/brainstorm-session.ts`](../pi/brainstorm-session.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](../pi/cards-tui.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`supervisorBrainstormTool`](#interface-supervisorBrainstormTool) | function | ×2 | ×3 | The supervisor's brainstorm tool of `brainstorm` for session `origin`, with its plan approval. | `packages/agent-factory/src/actions/brainstorm-session.ts:61-63` |
| [`BRAINSTORM_DIFF`](#interface-BRAINSTORM_DIFF) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/brainstorm-session.ts:31` |
| [`BRAINSTORM_TOOL`](#interface-BRAINSTORM_TOOL) | constant | ×1 | ×2 |  | `packages/agent-factory/src/actions/brainstorm-session.ts:32` |
| [`brainstormDiffMessage`](#interface-brainstormDiffMessage) | function | ×1 | ×1 | The marked brainstorm's turn diff for its supervisor. | `packages/agent-factory/src/actions/brainstorm-session.ts:199-211` |
| [`threadSupervisorDigest`](#interface-threadSupervisorDigest) | function | ×1 | ×1 | What changed in the brainstorm records of the bound supervisor thread `session` since it was last told; null when… | `packages/agent-factory/src/actions/brainstorm-session.ts:217-240` |
| [`BrainstormTool`](#interface-BrainstormTool) | type | ×0 | ×0 |  | `packages/agent-factory/src/actions/brainstorm-session.ts:65` |
| [`BranchEntry`](#interface-BranchEntry) | type | ×0 | ×0 |  | `packages/agent-factory/src/actions/brainstorm-session.ts:34` |
| [`supervisorDiffs`](#interface-supervisorDiffs) | function | ×0 | ×0 | The supervisor's view of each brainstorm log's changes since the seqs `seen` to the records of session `origin`, with… | `packages/agent-factory/src/actions/brainstorm-session.ts:150-196` |

<a id="interface-supervisorBrainstormTool"></a>

**`supervisorBrainstormTool`** · `packages/agent-factory/src/actions/brainstorm-session.ts:61-63` · function · ×2 files · ×3 uses

```ts
export function supervisorBrainstormTool(brainstorm: Brainstorm, origin: string): BrainstormTool
```

The supervisor's brainstorm tool of `brainstorm` for session `origin`, with its plan approval.

<a id="interface-BRAINSTORM_DIFF"></a>

**`BRAINSTORM_DIFF`** · `packages/agent-factory/src/actions/brainstorm-session.ts:31` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF
```

<a id="interface-BRAINSTORM_TOOL"></a>

**`BRAINSTORM_TOOL`** · `packages/agent-factory/src/actions/brainstorm-session.ts:32` · constant · ×1 files · ×2 uses

```ts
export const BRAINSTORM_TOOL
```

<a id="interface-brainstormDiffMessage"></a>

**`brainstormDiffMessage`** · `packages/agent-factory/src/actions/brainstorm-session.ts:199-211` · function · ×1 files · ×1 uses

```ts
export async function brainstormDiffMessage(origin: string, branch: Iterable<BranchEntry>)
```

The marked brainstorm's turn diff for its supervisor.

<a id="interface-threadSupervisorDigest"></a>

**`threadSupervisorDigest`** · `packages/agent-factory/src/actions/brainstorm-session.ts:217-240` · function · ×1 files · ×1 uses

```ts
export async function threadSupervisorDigest(session: string): Promise<{ text: string; tell(): Promise<void> } | null>
```

What changed in the brainstorm records of the bound supervisor thread `session` since it was last told; null when
nothing did, or the session is unbound or opened no brainstorm. `tell` records the seqs read as the binding's `seen`.

<a id="interface-BrainstormTool"></a>

**`BrainstormTool`** · `packages/agent-factory/src/actions/brainstorm-session.ts:65` · type · ×0 files · ×0 uses

```ts
export type BrainstormTool
```

<a id="interface-BranchEntry"></a>

**`BranchEntry`** · `packages/agent-factory/src/actions/brainstorm-session.ts:34` · type · ×0 files · ×0 uses

```ts
export type BranchEntry
```

<a id="interface-supervisorDiffs"></a>

**`supervisorDiffs`** · `packages/agent-factory/src/actions/brainstorm-session.ts:150-196` · function · ×0 files · ×0 uses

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
