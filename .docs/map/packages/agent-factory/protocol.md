# `packages/agent-factory/protocol`

The factory's own rules for its agents as prompt texts, one file per agent role or concern that roles share.

A role's general prompt is its definition, `agents/<role>.md` at the repository's root; the files here add the factory's rules to it. At launch an agent gets the files that its role's row in `../src/agents/agent-roles.ts` names, in that order, so a text is changed here and who receives it is changed there.

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`architect.md`](protocol/architect.md.md)             | Factory instructions for the architect, who links a plan's goals and writes their contracts before building starts. |
| [`asking.md`](protocol/asking.md.md)                   | Factory rules for agents on when and how to ask for a decision instead of settling it themselves. |
| [`coder.md`](protocol/coder.md.md)                     | Factory instructions for coders on tests, gates and where scratch files go. |
| [`committer.md`](protocol/committer.md.md)             | Factory instructions for the committer, the agent that writes the message of a commit the factory makes. |
| [`contracts.md`](protocol/contracts.md.md)             | Factory rule that a contract used by another repository comes with a check run in the provider's gates. |
| [`effort.md`](protocol/effort.md.md)                   | Factory rule that agents question a requirement whose effort is far out of proportion to its benefit. |
| [`every-task.md`](protocol/every-task.md.md)           | Factory rules for task work on header comments of changed files and on when to hand over. |
| [`explainer.md`](protocol/explainer.md.md)             | Factory instructions for the explainer, a read-only helper agent that answers a brief with a report. |
| [`fast-lane.md`](protocol/fast-lane.md.md)             | Factory instructions for a fast-lane edit, which the factory commits and merges without the agent testing it. |
| [`goal-links.md`](protocol/goal-links.md.md)           | Tells planning agents when one goal should be linked to another and how to read and change that graph. |
| [`hand-over.md`](protocol/hand-over.md.md)             | Factory rule that an agent's result counts only when handed over through the named tool. |
| [`map.md`](protocol/map.md.md)                         | Tells factory agents how far to trust the repository map's overviews, header comments and rules. |
| [`orchestrator.md`](protocol/orchestrator.md.md)       | Factory instructions for the orchestrator, who cuts a wave's goal into tasks, settles contracts and rules on blocks. |
| [`planner.md`](protocol/planner.md.md)                 | Factory instructions for the planner, who changes links and goals across all open plans of a repository. |
| [`read-only-shell.md`](protocol/read-only-shell.md.md) | Shared prompt fragment telling agents that may only read how they are allowed to use their shell. |
| [`reviewer.md`](protocol/reviewer.md.md)               | Factory instructions for reviewers: what they are given, how to report a verdict and how to check a running app. |
| [`scout.md`](protocol/scout.md.md)                     | Factory instructions for scouts, read-only agents that answer a question on the code and keep its map current. |
| [`task-agent.md`](protocol/task-agent.md.md)           | Factory instructions for an agent working on one task: whom to ask, what to settle itself and which files to touch. |
| [`test-suites.md`](protocol/test-suites.md.md)         | Factory rule that agents do not run full test suites, because the factory runs them itself. |
