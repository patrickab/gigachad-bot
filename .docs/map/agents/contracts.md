# `agents/contracts`

?

## Parent

- [`agents/`](../agents.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`architect-done.ts`](contracts/architect-done.ts.md)           | What the architect ends its turn with: its decisions and, per specification of the plan, the contracts it provides and… |
| [`code-findings.ts`](contracts/code-findings.ts.md)             | What an exploring scout answers with: the findings about the code it wants recorded. |
| [`coder-done.ts`](contracts/coder-done.ts.md)                   | What a coder or documenter ends its work with: what it did and what is left, for its orchestrator, code and the next… |
| [`commit-message.ts`](contracts/commit-message.ts.md)           | The commit message of a change, as its coder or a committer hands it over, with the limits its receiver holds it to. |
| [`contract.ts`](contracts/contract.ts.md)                       | What a contract of an agent's hand-over is and how a value is held against it: strictly when an agent wrote it… |
| [`finding-outcomes.ts`](contracts/finding-outcomes.ts.md)       | What an explainer answers with: what became of each finding it checked, with its rating and explanation. |
| [`finding-translation.ts`](contracts/finding-translation.ts.md) | What the cheap model hands over when it puts a review's findings into plain language for the user. |
| [`index.ts`](contracts/index.ts.md)                             | The contracts agents hand over their results with and the shapes others share with them, each defined once: TypeScript… |
| [`orchestration-done.ts`](contracts/orchestration-done.ts.md)   | What a wave's orchestrator closes a turn with: what the wave builds, the decisions that changed and what the owner… |
| [`page-verdicts.ts`](contracts/page-verdicts.ts.md)             | What a scout that checks pages of the repository's map answers with: its verdict on each page, the wrong documentation… |
| [`planner-done.ts`](contracts/planner-done.ts.md)               | What the planner ends its run with: what it did about the links between open plans, for the session that asked and the… |
| [`rule-on-findings.ts`](contracts/rule-on-findings.ts.md)       | What a wave's orchestrator decides on review findings whose rejection the reviewer did not accept. |
| [`shapes.ts`](contracts/shapes.ts.md)                           | The shapes several contracts and the factory's answers use, each defined here once. |
| [`submit-report.ts`](contracts/submit-report.ts.md)             | What a scout or an explainer ends its run with: its report. |
| [`submit-verdict.ts`](contracts/submit-verdict.ts.md)           | What a reviewer ends its review with: the findings that decide over the change, what became of earlier ones, its checks… |
| [`wave-changelog.ts`](contracts/wave-changelog.ts.md)           | What a wave's orchestrator hands over once the wave is reviewed: its changelog entry and its summary for the user. |
| [`workflow-list.ts`](contracts/workflow-list.ts.md)             | What the scout that lists a repository's workflows answers with. |
