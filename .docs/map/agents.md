# `agents`

?

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                           | Description |
| ---------------------------------------------- | --- |
| [`contracts/`](agents/contracts.md)            | ? |
| [`architect.md`](agents/architect.md.md)       | General prompt and built-in tools of the architect agent, which writes the contracts between parts of a plan. |
| [`coder.md`](agents/coder.md.md)               | General prompt and built-in tools of the coder agent, which builds one described change with its tests. |
| [`committer.md`](agents/committer.md.md)       | General prompt and read-only tools of the committer agent, which writes the commit message of a finished change. |
| [`documenter.md`](agents/documenter.md.md)     | General prompt and built-in tools of the documenter agent, which writes documentation, prompts and other text. |
| [`explainer.md`](agents/explainer.md.md)       | General prompt and read-only tools of the explainer agent, which answers its brief in the form the brief asks for. |
| [`orchestrator.md`](agents/orchestrator.md.md) | General prompt of the orchestrator agent: how to cut a goal into contracts, tasks and tests for parallel coders. |
| [`package.json`](agents/package.json.md)       | Makes the agent definitions and their hand-over contracts a workspace package that the factory depends on. |
| [`planner.md`](agents/planner.md.md)           | General prompt and read-only tools of the planner agent, which reduces the dependencies between open plans. |
| [`reviewer.md`](agents/reviewer.md.md)         | General prompt of the reviewer agent: the standards it judges a change against and how it rates what it finds. |
| [`scout.md`](agents/scout.md.md)               | General prompt and read-only tools of the scout agent, which answers one concern about a codebase with a report. |
