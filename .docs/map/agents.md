# `agents`

Defines the agent factory's agents by their prompts and tools, and the shapes in which they hand over results.

Each role the factory runs, such as coder, reviewer or planner, has a definition here in harness-bridge's agent file format: what the role is, its general prompt and, for some, its built-in tools. The factory adds its own protocol texts and factory tools, so a definition run alone lacks them, and a task in its fast lane, a shortened way of running a task, gets a short system prompt without the definition's text. Instructions that apply to this repository only lie apart, in `.factory/agents/`.

A contract is the schema of what an agent ends its work or answers with, so that the writing agent and the reading code cannot disagree on it. The factory turns each contract in `contracts/` into a tool the agent calls, and the backend's Python models and the factory's published TypeScript types are generated from the same schemas by `scripts/sync-factory-answers.sh`. The folder is a workspace package the factory depends on, so a factory release holds it and a change reaches the installed command only after a promotion.

## Boundaries

- The contracts are written and checked with harness-bridge's schema kit, a workspace dependency (agents/package.json)
- The factory depends on this folder as the package `agent-definitions`, and genai-host loads the contracts too (agents/package.json, deploy/lib.sh)
- Models and types generated from the contracts are not edited by hand (AGENTS.md)

## Where to change

- Change how review findings are rated, or when an improvement is not worth its complexity: `agents/reviewer.md`
- Change how a goal is cut into contracts, tasks and tests for parallel coders: `agents/orchestrator.md`
- Change the fields an agent must hand over: `agents/contracts`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                           | Description |
| ---------------------------------------------- | --- |
| [`contracts/`](agents/contracts.md)            | Defines once the shapes in which agents hand over their results to the agent factory and other readers. |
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
