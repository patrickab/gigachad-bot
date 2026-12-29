# `agents/contracts/contract.ts`

Defines what an agent's hand-over contract is and how a value is checked against it, strictly or tolerantly.

An agent's fresh hand-over is checked strictly so that it can correct its mistakes; a stored or received one is read tolerantly so that fields a schema no longer knows do not break it.

Consumes:
- Schema compiling and validation of `harness-bridge/schema`

Provides:
- A strict check whose fault names each wrong place
- A tolerant read that drops unknown fields and throws when the rest does not fit

Invariants:
- A contract's name is also its tool's name: unique and never reused with another meaning
- Every object of a contract schema is closed (`additionalProperties: false`); the strict check refuses unknown fields through that alone

Facts:
- The tolerant read strips fields only along `properties`, `items` and `anyOf`: other schema keywords need handling here

## Directory

- [`agents/contracts/`](../contracts.md)

## Imported by

- [`agents/contracts/architect-done.ts`](architect-done.ts.md)
- [`agents/contracts/code-findings.ts`](code-findings.ts.md)
- [`agents/contracts/coder-done.ts`](coder-done.ts.md)
- [`agents/contracts/commit-message.ts`](commit-message.ts.md)
- [`agents/contracts/finding-outcomes.ts`](finding-outcomes.ts.md)
- [`agents/contracts/finding-translation.ts`](finding-translation.ts.md)
- [`agents/contracts/index.ts`](index.ts.md)
- [`agents/contracts/orchestration-done.ts`](orchestration-done.ts.md)
- [`agents/contracts/page-verdicts.ts`](page-verdicts.ts.md)
- [`agents/contracts/planner-done.ts`](planner-done.ts.md)
- [`agents/contracts/rule-on-findings.ts`](rule-on-findings.ts.md)
- [`agents/contracts/submit-report.ts`](submit-report.ts.md)
- [`agents/contracts/submit-verdict.ts`](submit-verdict.ts.md)
- [`agents/contracts/wave-changelog.ts`](wave-changelog.ts.md)
- [`agents/contracts/workflow-list.ts`](workflow-list.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentContract`](#interface-AgentContract) | interface | ×15 | ×15 |  | `agents/contracts/contract.ts:7-14` |
| [`checkWritten`](#interface-checkWritten) | function | ×1 | ×0 | Strict: unknown fields are refused. `fault` names each place (`goal_conflicts.0.goals`) and what is wrong there. | `agents/contracts/contract.ts:17-25` |
| [`readStored`](#interface-readStored) | function | ×1 | ×0 | Tolerant: drops unknown fields. Throws when the rest does not fit the contract. | `agents/contracts/contract.ts:28-32` |

<a id="interface-AgentContract"></a>

**`AgentContract`** · `agents/contracts/contract.ts:7-14` · interface · ×15 files · ×15 uses

```ts
export interface AgentContract<T>
```

<a id="interface-checkWritten"></a>

**`checkWritten`** · `agents/contracts/contract.ts:17-25` · function · ×1 files · ×0 uses

```ts
export function checkWritten<T>(contract: AgentContract<T>, value: unknown): { ok: true; value: T } | { ok: false; fault: string }
```

Strict: unknown fields are refused. `fault` names each place (`goal_conflicts.0.goals`) and what is wrong there.

<a id="interface-readStored"></a>

**`readStored`** · `agents/contracts/contract.ts:28-32` · function · ×1 files · ×0 uses

```ts
export function readStored<T>(contract: AgentContract<T>, value: unknown): T
```

Tolerant: drops unknown fields. Throws when the rest does not fit the contract.
