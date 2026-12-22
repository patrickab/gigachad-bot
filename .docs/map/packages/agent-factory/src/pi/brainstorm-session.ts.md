# `packages/agent-factory/src/pi/brainstorm-session.ts`

The repository's brainstorm inside a factory session: a Pi session that holds no task and whose origin (session id) is…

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
| [`brainstormDiffMessage`](#interface-brainstormDiffMessage) | function | ×1 | ×1 | The marked brainstorm's turn diff for its supervisor. | `packages/agent-factory/src/pi/brainstorm-session.ts:206-218` |
| [`registerBrainstormTools`](#interface-registerBrainstormTools) | function | ×1 | ×2 | Once `origin` is marked, open its brainstorm and register the supervisor's brainstorm tool, once per extension. | `packages/agent-factory/src/pi/brainstorm-session.ts:57-64` |
| [`supervisorBrainstormTool`](#interface-supervisorBrainstormTool) | function | ×1 | ×2 | The supervisor's brainstorm tool of `brainstorm` for session `origin`, with its plan approval. | `packages/agent-factory/src/pi/brainstorm-session.ts:67-69` |
| [`threadSupervisorDigest`](#interface-threadSupervisorDigest) | function | ×1 | ×1 | What changed in the brainstorm records of the bound supervisor thread `session` since it was last told; null when… | `packages/agent-factory/src/pi/brainstorm-session.ts:224-247` |
| [`BrainstormTool`](#interface-BrainstormTool) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/brainstorm-session.ts:71` |
| [`BranchEntry`](#interface-BranchEntry) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/brainstorm-session.ts:34` |
| [`supervisorDiffs`](#interface-supervisorDiffs) | function | ×0 | ×0 | The supervisor's view of each brainstorm log's changes since the seqs `seen` to the records of session `origin`, with… | `packages/agent-factory/src/pi/brainstorm-session.ts:157-203` |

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

**`brainstormDiffMessage`** · `packages/agent-factory/src/pi/brainstorm-session.ts:206-218` · function · ×1 files · ×1 uses

```ts
export async function brainstormDiffMessage(origin: string, branch: Iterable<BranchEntry>)
```

The marked brainstorm's turn diff for its supervisor.

<a id="interface-registerBrainstormTools"></a>

**`registerBrainstormTools`** · `packages/agent-factory/src/pi/brainstorm-session.ts:57-64` · function · ×1 files · ×2 uses

```ts
export async function registerBrainstormTools(pi: ExtensionAPI, origin: string): Promise<void>
```

Once `origin` is marked, open its brainstorm and register the supervisor's brainstorm tool, once per extension.

<a id="interface-supervisorBrainstormTool"></a>

**`supervisorBrainstormTool`** · `packages/agent-factory/src/pi/brainstorm-session.ts:67-69` · function · ×1 files · ×2 uses

```ts
export function supervisorBrainstormTool(brainstorm: Brainstorm, origin: string): BrainstormTool
```

The supervisor's brainstorm tool of `brainstorm` for session `origin`, with its plan approval.

<a id="interface-threadSupervisorDigest"></a>

**`threadSupervisorDigest`** · `packages/agent-factory/src/pi/brainstorm-session.ts:224-247` · function · ×1 files · ×1 uses

```ts
export async function threadSupervisorDigest(session: string): Promise<{ text: string; tell(): Promise<void> } | null>
```

What changed in the brainstorm records of the bound supervisor thread `session` since it was last told; null when
nothing did, or the session is unbound or opened no brainstorm. `tell` records the seqs read as the binding's `seen`.

<a id="interface-BrainstormTool"></a>

**`BrainstormTool`** · `packages/agent-factory/src/pi/brainstorm-session.ts:71` · type · ×0 files · ×0 uses

```ts
export type BrainstormTool
```

<a id="interface-BranchEntry"></a>

**`BranchEntry`** · `packages/agent-factory/src/pi/brainstorm-session.ts:34` · type · ×0 files · ×0 uses

```ts
export type BranchEntry
```

<a id="interface-supervisorDiffs"></a>

**`supervisorDiffs`** · `packages/agent-factory/src/pi/brainstorm-session.ts:157-203` · function · ×0 files · ×0 uses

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
