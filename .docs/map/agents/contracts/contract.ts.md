# `agents/contracts/contract.ts`

What a contract of an agent's hand-over is and how a value is held against it: strictly when an agent wrote it…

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
| [`AgentContract`](#interface-AgentContract) | interface | ×15 | ×15 |  | `agents/contracts/contract.ts:7-16` |
| [`checkWritten`](#interface-checkWritten) | function | ×1 | ×0 | Strict: unknown fields are refused. `fault` names each place (`goal_conflicts.0.goals`) and what is wrong there. | `agents/contracts/contract.ts:19-27` |
| [`readStored`](#interface-readStored) | function | ×1 | ×0 | Tolerant: translates older forms and drops unknown fields. Throws when the rest does not fit the contract. | `agents/contracts/contract.ts:30-35` |

<a id="interface-AgentContract"></a>

**`AgentContract`** · `agents/contracts/contract.ts:7-16` · interface · ×15 files · ×15 uses

```ts
export interface AgentContract<T>
```

<a id="interface-checkWritten"></a>

**`checkWritten`** · `agents/contracts/contract.ts:19-27` · function · ×1 files · ×0 uses

```ts
export function checkWritten<T>(contract: AgentContract<T>, value: unknown): { ok: true; value: T } | { ok: false; fault: string }
```

Strict: unknown fields are refused. `fault` names each place (`goal_conflicts.0.goals`) and what is wrong there.

<a id="interface-readStored"></a>

**`readStored`** · `agents/contracts/contract.ts:30-35` · function · ×1 files · ×0 uses

```ts
export function readStored<T>(contract: AgentContract<T>, value: unknown): T
```

Tolerant: translates older forms and drops unknown fields. Throws when the rest does not fit the contract.
