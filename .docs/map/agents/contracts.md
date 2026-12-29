# `agents/contracts`

Defines once the shapes in which agents hand over their results to the agent factory and other readers.

A contract is the schema of what an agent ends its work or answers with, such as a coder's report or a reviewer's verdict, so that the writing agent and the reading code cannot disagree on it. The factory makes a tool of each contract, and a retired one stays while a thread may still hold it (index.ts). What an agent writes is checked strictly, with unknown fields refused, while a stored value is read tolerantly, with unknown fields dropped (contract.ts).

Each contract builds on the common contract form and, where several share a shape, on the shared shapes, and `index.ts` lists them all by name. The backend's Python models and the factory's published TypeScript types are generated from these schemas by `scripts/sync-factory-answers.sh`, so those copies are not edited by hand.

## Boundaries

- The factory's answers use shapes defined here too, so a change to a shared shape reaches more than what agents hand over (shapes.ts)

## Where to change

- Add a new hand-over or retire one: `agents/contracts/contract.ts`, `agents/contracts/index.ts`

## Parent

- [`agents/`](../agents.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`architect-done.ts`](contracts/architect-done.ts.md)           | Defines what the architect agent hands over at the end: its decisions and each specification's contracts. |
| [`code-findings.ts`](contracts/code-findings.ts.md)             | Defines how an exploring scout hands over the problems in the code that it wants recorded. |
| [`coder-done.ts`](contracts/coder-done.ts.md)                   | Defines the report a coder or documenter agent hands over when its work ends or is stopped. |
| [`commit-message.ts`](contracts/commit-message.ts.md)           | Defines the commit message and changelog entry an agent hands over for its change, with their size limits. |
| [`contract.ts`](contracts/contract.ts.md)                       | Defines what an agent's hand-over contract is and how a value is checked against it, strictly or tolerantly. |
| [`finding-outcomes.ts`](contracts/finding-outcomes.ts.md)       | Defines how an explainer agent reports what became of each recorded finding it checked in the code. |
| [`finding-translation.ts`](contracts/finding-translation.ts.md) | Defines how a cheap model hands over a code review's findings in plain language for the user. |
| [`index.ts`](contracts/index.ts.md)                             | Gathers all agent hand-over contracts, for the factory's tools and for the models Python code reads. |
| [`orchestration-done.ts`](contracts/orchestration-done.ts.md)   | Defines how a wave's orchestrator closes a turn: what the wave builds, its decisions and what the owner meets. |
| [`page-verdicts.ts`](contracts/page-verdicts.ts.md)             | Defines how a scout that checks repository map pages reports its verdict on each page and the errors found. |
| [`planner-done.ts`](contracts/planner-done.ts.md)               | Defines what the planner agent hands over: its changes to the links between open plans and what it left open. |
| [`rule-on-findings.ts`](contracts/rule-on-findings.ts.md)       | Defines how a wave's orchestrator rules on review findings whose rejection the reviewer did not accept. |
| [`shapes.ts`](contracts/shapes.ts.md)                           | Defines the shapes several hand-over contracts and factory answers share, such as review findings and severities. |
| [`submit-report.ts`](contracts/submit-report.ts.md)             | Defines how a scout or explainer agent hands over its report, as one text. |
| [`submit-verdict.ts`](contracts/submit-verdict.ts.md)           | Defines the verdict a reviewer agent hands over: findings, earlier ones settled, UI checks and a user report. |
| [`wave-changelog.ts`](contracts/wave-changelog.ts.md)           | Defines how a wave's orchestrator hands over the reviewed wave's changelog entry and its summary for the user. |
| [`workflow-list.ts`](contracts/workflow-list.ts.md)             | Defines how a scout hands over the list of a repository's workflows, from what triggers each to its result. |

## Entry points

- [`agents/contracts/index.ts`](contracts/index.ts.md) — The hand-over contracts of the factory's agents
