# `packages/agent-factory/roles`

Role files of the factory's agents: the prompt, the tools and the answer format each kind of agent works with.

The factory hands different work to different agents: planning interfaces between parts, reducing the links between plans, splitting work into tasks, coding, reviewing, exploring code, checking and explaining findings, and writing commit messages. For an agent that runs as a thread of the shared agent engine, each role's file fixes what it is told, what it may touch and in which form it must answer; for one that runs in a Pi process of its own, the factory takes only the prompt from here and the tools and answer format from its code (`src/agents/agent-roles.ts`, `src/pi/reviewer-tool.ts`). The factory adds the model, the thinking level and the briefing for the job at each run. The coder's file is the exception: its real instructions arrive with the first briefing, and it serves the documentation agent too. Two files are no role: prompt text that several roles share, on the read-only shell and on links between goals.

## Boundaries

- The answer formats of architect, orchestrator and reviewer must have the same fields as the parameters of the closing tools in `src/pi/reviewer-tool.ts`; the orchestrator's and reviewer's files limit some values more strictly than those tools
- Model names in these files are required placeholders: the factory sets the real model at each run
- The shared read-only shell text only informs agents; the refusal of writing commands is enforced elsewhere

## Where to change

- Change what the reviewer checks or what makes it reject: `packages/agent-factory/roles/reviewer.role.md`
- Change how work is cut into tasks: `packages/agent-factory/roles/orchestrator.role.md`
- Give coding or documentation agents another tool in the engine: `packages/agent-factory/roles/coder.role.md`
- Change when one goal must wait for another: `packages/agent-factory/roles/goal-links.md`

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`architect.role.md`](roles/architect.role.md.md)       | Prompt and built-in tools of the architect, the agent that defines the interfaces between a plan's parts. |
| [`coder.role.md`](roles/coder.role.md.md)               | Sets up the coding and documentation agents when they run as engine threads: their built-in tools. |
| [`committer.role.md`](roles/committer.role.md.md)       | Prompt and tools of the agent that writes the commit message for a change someone else made. |
| [`explainer.role.md`](roles/explainer.role.md.md)       | ? |
| [`goal-links.md`](roles/goal-links.md.md)               | Prompt section telling factory agents when one goal should wait for another and how to read and change those links. |
| [`orchestrator.role.md`](roles/orchestrator.role.md.md) | Prompt and built-in tools of the orchestrator, the agent that splits a wave's goal into tasks for coders. |
| [`planner.role.md`](roles/planner.role.md.md)           | Role file and prompt of the planner, the optional agent that reduces the links between the goals of open plans. |
| [`read-only-shell.md`](roles/read-only-shell.md.md)     | Shared prompt fragment telling agents that may only read how they are allowed to use their shell. |
| [`reviewer.role.md`](roles/reviewer.role.md.md)         | Prompt and built-in tools of the reviewer, the agent that judges a change before it may merge. |
| [`scout.role.md`](roles/scout.role.md.md)               | Prompt and built-in tools of the scout, the read-only agent that explores code to answer one question. |
