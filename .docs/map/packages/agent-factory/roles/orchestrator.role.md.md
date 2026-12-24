# `packages/agent-factory/roles/orchestrator.role.md`

Prompt, tools and answer format of the orchestrator, the agent that splits a wave's goal into tasks for coders.

A wave is a planned set of tasks built on one branch. Its orchestrator writes the contracts the tasks build against, cuts and orders the tasks, answers the coders' questions and rules on blocked or rejected work. The prompt teaches how to cut so that coders work in parallel, and when to ask the supervisor instead of deciding.

Consumes:
- Model and thinking level from the factory at each run
- A brief with the goal, the plan's state, the contracts, the map of the named directories and the plan's scouts
- Handoffs of finished coders, which the factory collects and shows at the start of the next turn
- The shared read-only shell rules

Provides:
- The orchestrator's fixed prompt and granted tools
- The answer schema that closes a turn: summary, decisions, deviations, changes the owner sees, breaking changes, at most two follow-ups, and limits

Invariants:
- The answer schema has the same fields as the parameters of the closing tool in `src/pi/reviewer-tool.ts`, so a change goes into both; it lists the two allowed audiences, which the tool takes as free text and checks itself
- The prompt forbids the orchestrator to write files or commit; it works through contracts and tasks

Facts:
- A turn that answers a coder's question uses its own schema from `src/wave/orchestrator.ts`, not the one here
- A coder gets an answer only through a task message: the orchestrator's reply text reaches nobody
- Only entries marked for the owner reach the plan's owner notes; breaking changes carry no such mark
- An added task starts at once unless it waits for another, so contracts have to be written before the tasks that use them
- A closing after a ruling restates everything in full, not only what changed
- The model named in the file is a placeholder the role file format requires, never the one used

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
