# `packages/agent-factory/src/pi/reviewer-tool.ts`

Gives the reviewer, orchestrator and architect agents their tools and records what each ends its turn with

Beside coders, the factory runs three agents that judge or plan: the reviewer of a wave (a group of tasks built together), its orchestrator, which sets up the tasks, and the plan's architect. Each must end its turn with a structured result the factory can act on, not with prose. This module registers the tools of all three and checks those results; it stores the orchestrator's decisions itself and hands the rest on as the result of the call.

Consumes:
- The current agent's values, which tell the three roles apart and name the wave, task and plan store
- The agent tool table for the tools shared with threads, except `factory`, `scout` and `feedback`, which their own modules register
- The plan's contracts, the agreements between tasks and waves that orchestrator and architect write

Provides:
- The turn-ending tools of the three roles, and the effects of the orchestrator's and architect's for a thread's handoff
- Decisions stored as a fact of the wave's own contract, and owner notes gathered from the closing entries marked for the owner
- A single notice to an orchestrator that wrote much without a result

Invariants:
- The verdict parameters and the handoff schema of `roles/reviewer.role.md` are changed together; they differ in that the handoff also refuses an empty `file` or `text`
- Contract writes and the turn-ending call run in the order of their block: Pi starts a block's calls at once, and a later one can name what an earlier one wrote
- An architect's result is refused when it names a contract the plan's store lacks

Facts:
- Reviewer sessions are resumed for every review: tool results older than the current assignment are replaced by fixed stubs, identical at every request so the cached prompt prefix holds
- The `browser` tool is registered even when a review has no preview, so the session's tools stay the same
- The `factory` tool is registered again at every session start, because its schema follows the assigned role
- The audience of a closing entry is a plain string checked by hand, so a refusal can name the field and show a valid example
- A user's own Pi gets only the shell guard, `submit_verdict` and the stubbing of tool results older than the process

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/factory-agent.ts`](factory-agent.ts.md)
- [`packages/agent-factory/src/pi/feedback-tool.ts`](feedback-tool.ts.md)
- [`packages/agent-factory/src/pi/read-only-bash.ts`](read-only-bash.ts.md)
- [`packages/agent-factory/src/pi/register-factory-tool.ts`](register-factory-tool.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](scout-tool.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](../views/agent-view.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/architect-runner.ts`](../plan/architect-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OrchestrationDoneParams`](#interface-OrchestrationDoneParams) | type | ×1 | ×1 |  | `packages/agent-factory/src/pi/reviewer-tool.ts:92` |
| [`recordArchitecture`](#interface-recordArchitecture) | function | ×1 | ×1 | `architect_done`'s effect: checks the decisions and that the plan's store `store` holds every contract named. | `packages/agent-factory/src/pi/reviewer-tool.ts:172-180` |
| [`recordOrchestration`](#interface-recordOrchestration) | function | ×1 | ×1 | `orchestration_done`'s effect: checks the closing and adds its decisions as a fact of the wave's own contract; answers… | `packages/agent-factory/src/pi/reviewer-tool.ts:158-169` |
| [`ARCHITECT_DONE_PARAMS`](#interface-ARCHITECT_DONE_PARAMS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pi/reviewer-tool.ts:136-141` |
| [`ArchitectDoneParams`](#interface-ArchitectDoneParams) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/reviewer-tool.ts:142` |
| [`NOTIFY_TOOL`](agent-tools.ts.md#interface-NOTIFY_TOOL) | re-export | ×0 | ×0 | from packages/agent-factory/src/pi/agent-tools.ts | `packages/agent-factory/src/pi/reviewer-tool.ts:63` |
| [`ORCHESTRATION_DONE_PARAMS`](#interface-ORCHESTRATION_DONE_PARAMS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pi/reviewer-tool.ts:83-91` |
| [`ORCHESTRATOR_NOTICE_TOKENS`](#interface-ORCHESTRATOR_NOTICE_TOKENS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pi/reviewer-tool.ts:214` |
| [`ORCHESTRATOR_NOTICE_TYPE`](#interface-ORCHESTRATOR_NOTICE_TYPE) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pi/reviewer-tool.ts:215` |
| [`ReviewerIds`](agent-tools.ts.md#interface-ReviewerIds) | re-export | ×0 | ×0 | from packages/agent-factory/src/pi/agent-tools.ts | `packages/agent-factory/src/pi/reviewer-tool.ts:63` |
| [`VERDICT_PARAMS`](#interface-VERDICT_PARAMS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pi/reviewer-tool.ts:109-133` |
| [`VerdictParams`](#interface-VerdictParams) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/reviewer-tool.ts:134` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/agent-factory/src/pi/reviewer-tool.ts:332-337` |
| [`registerOutputNotice`](#interface-registerOutputNotice) | function | ×0 | ×0 | Tells the orchestrator once per crossing, before its next model turn, to submit what it has or ask the supervisor. | `packages/agent-factory/src/pi/reviewer-tool.ts:223-232` |
| [`registerReviewerTools`](#interface-registerReviewerTools) | function | ×0 | ×0 | `scout`, `feedback` and `notify_supervisor` of a wave's reviewer; none ends the review. | `packages/agent-factory/src/pi/reviewer-tool.ts:269-276` |

<a id="interface-OrchestrationDoneParams"></a>

**`OrchestrationDoneParams`** · `packages/agent-factory/src/pi/reviewer-tool.ts:92` · type · ×1 files · ×1 uses

```ts
export type OrchestrationDoneParams
```

<a id="interface-recordArchitecture"></a>

**`recordArchitecture`** · `packages/agent-factory/src/pi/reviewer-tool.ts:172-180` · function · ×1 files · ×1 uses

```ts
export async function recordArchitecture(store: string, params: ArchitectDoneParams): Promise<{ decisions: WaveDecision[]; specifications: SpecificationContracts[] }>
```

`architect_done`'s effect: checks the decisions and that the plan's store `store` holds every contract named.

<a id="interface-recordOrchestration"></a>

**`recordOrchestration`** · `packages/agent-factory/src/pi/reviewer-tool.ts:158-169` · function · ×1 files · ×1 uses

```ts
export async function recordOrchestration(params: OrchestrationDoneParams, ids: { wave: string; plan: string }): Promise<OrchestrationClosing>
```

`orchestration_done`'s effect: checks the closing and adds its decisions as a fact of the wave's own contract; answers
the closing. Throws `invalid` for a blank summary, an entry without a valid audience or an incomplete decision.

<a id="interface-ARCHITECT_DONE_PARAMS"></a>

**`ARCHITECT_DONE_PARAMS`** · `packages/agent-factory/src/pi/reviewer-tool.ts:136-141` · constant · ×0 files · ×0 uses

```ts
export const ARCHITECT_DONE_PARAMS
```

<a id="interface-ArchitectDoneParams"></a>

**`ArchitectDoneParams`** · `packages/agent-factory/src/pi/reviewer-tool.ts:142` · type · ×0 files · ×0 uses

```ts
export type ArchitectDoneParams
```

<a id="interface-NOTIFY_TOOL"></a>

**`NOTIFY_TOOL`** · `packages/agent-factory/src/pi/reviewer-tool.ts:63` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md#interface-NOTIFY_TOOL)

<a id="interface-ORCHESTRATION_DONE_PARAMS"></a>

**`ORCHESTRATION_DONE_PARAMS`** · `packages/agent-factory/src/pi/reviewer-tool.ts:83-91` · constant · ×0 files · ×0 uses

```ts
export const ORCHESTRATION_DONE_PARAMS
```

<a id="interface-ORCHESTRATOR_NOTICE_TOKENS"></a>

**`ORCHESTRATOR_NOTICE_TOKENS`** · `packages/agent-factory/src/pi/reviewer-tool.ts:214` · constant · ×0 files · ×0 uses

```ts
export const ORCHESTRATOR_NOTICE_TOKENS
```

<a id="interface-ORCHESTRATOR_NOTICE_TYPE"></a>

**`ORCHESTRATOR_NOTICE_TYPE`** · `packages/agent-factory/src/pi/reviewer-tool.ts:215` · constant · ×0 files · ×0 uses

```ts
export const ORCHESTRATOR_NOTICE_TYPE
```

<a id="interface-ReviewerIds"></a>

**`ReviewerIds`** · `packages/agent-factory/src/pi/reviewer-tool.ts:63` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md#interface-ReviewerIds)

<a id="interface-VERDICT_PARAMS"></a>

**`VERDICT_PARAMS`** · `packages/agent-factory/src/pi/reviewer-tool.ts:109-133` · constant · ×0 files · ×0 uses

```ts
export const VERDICT_PARAMS
```

<a id="interface-VerdictParams"></a>

**`VerdictParams`** · `packages/agent-factory/src/pi/reviewer-tool.ts:134` · type · ×0 files · ×0 uses

```ts
export type VerdictParams
```

<a id="interface-default"></a>

**`default`** · `packages/agent-factory/src/pi/reviewer-tool.ts:332-337` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI)
```

<a id="interface-registerOutputNotice"></a>

**`registerOutputNotice`** · `packages/agent-factory/src/pi/reviewer-tool.ts:223-232` · function · ×0 files · ×0 uses

```ts
export function registerOutputNotice(pi: ExtensionAPI): void
```

Tells the orchestrator once per crossing, before its next model turn, to submit what it has or ask the supervisor.

<a id="interface-registerReviewerTools"></a>

**`registerReviewerTools`** · `packages/agent-factory/src/pi/reviewer-tool.ts:269-276` · function · ×0 files · ×0 uses

```ts
export function registerReviewerTools(pi: ExtensionAPI, ids: ReviewerIds): void
```

`scout`, `feedback` and `notify_supervisor` of a wave's reviewer; none ends the review.
