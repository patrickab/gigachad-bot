# `packages/agent-factory/roles/orchestrator.role.md`

Prompt, tools and answer format of the orchestrator, the agent that splits a wave's goal into tasks for coders.

A wave is a planned set of tasks built on one branch. Its orchestrator writes the contracts the tasks build against, cuts and orders the tasks, answers the coders' questions and rules on blocked or rejected work. The prompt teaches how to cut so that coders work in parallel, and when to ask the supervisor instead of deciding.

Consumes:
- Model and thinking level from the factory at each run
- A brief with the goal, the plan's state, the contracts, the map of the named directories and the plan's scouts
- The shared read-only shell rules

Provides:
- The orchestrator's fixed prompt and granted tools
- The answer schema that closes a turn: summary, decisions, deviations, changes the owner sees, breaking changes, follow-ups and limits

Invariants:
- The answer schema equals the parameters of the closing tool in `src/pi/reviewer-tool.ts`: a change goes into both
- The orchestrator never writes files or commits; it works through contracts and tasks

Facts:
- A turn that answers a coder's question uses its own schema from `src/wave/orchestrator.ts`, not the one here
- A coder gets an answer only through a task message: the orchestrator's reply text reaches nobody
- Only entries marked for the owner reach the plan's owner notes
- An added task starts at once, so contracts have to be written before the tasks that use them
- A closing after a ruling restates everything in full, not only what changed
- The model named in the file is a placeholder the role file format requires, never the one used

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
