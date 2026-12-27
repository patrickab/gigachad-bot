# `packages/agent-factory/roles/orchestrator.role.md`

Prompt and built-in tools of the orchestrator, the agent that splits a wave's goal into tasks for coders.

A wave is a planned set of tasks built on one branch. Its orchestrator writes the contracts the tasks build against, cuts and orders the tasks, answers the coders' questions and rules on blocked or rejected work. The prompt teaches how to cut so that coders work in parallel, when to ask the supervisor, how to agree with other orchestrators by message, and when to link its own goal to another wave's.

Consumes:
- Model and thinking level from the factory at each run
- A brief with the goal, its contracts, the index of the waves around its own, the map of the named directories and the plan's scouts
- The goal-link rules (`roles/goal-links.md`), which the file refers to by their heading and does not repeat
- Handoffs of finished coders and syncs of the wave's branch, shown at the start of a turn
- The `factory_message` tool and its pools `orchestrator/<wave>` (with the supervisor), `plan/<plan>` (with linked orchestrators) and `coder/<wave>/<key>` (with one coder each)
- The `DecisionAsk` shape of `src/answers.ts`, sent as `data.ask` with a decision asked of the supervisor

Provides:
- The orchestrator's fixed prompt and the built-in tools of its thread

Invariants:
- The prompt forbids the orchestrator to write files or commit; it works through contracts and tasks
- It changes only links of the goals its own wave serves and moves no goal

Facts:
- Its factory tools are its row of `ROLES` (`src/agents/agent-roles.ts`), its answer format a TypeScript schema, never this file: the closing is `ORCHESTRATION_DONE_PARAMS` in `src/wave/orchestration-closing.ts`; other turn kinds have schemas in `src/wave/orchestrator.ts`
- The prompt has the first closing state every decision under a key, and a later one only new, changed and `withdrawn` ones; the other closing fields are stated whole each time
- The prompt has every closing set `plan_complete`, false while tasks are still to be added after a handoff, and says which coder handoffs and syncs wake the orchestrator: the code that decides this lies in `src/wave/`, `src/task/` and `src/central-worktree/`
- Its `bash` is Pi's built-in one, which `src/agents/thread-agent.ts` puts behind the read-only guard; it is not a server tool
- An engine thread's system prompt is the composed one, which holds this file's text; the shell rules come with it, not from the role file
- A coder gets an answer only through `reply` of `factory_message`: what the orchestrator writes at a turn's end reaches nobody
- An agreement between orchestrators counts only once it is in a contract, a specification or the graph
- Only entries marked for the owner reach the plan's owner notes; breaking changes carry no such mark
- An added task starts at once unless it waits for another, so contracts have to be written before the tasks that use them
- The model named in the file is a placeholder the role file format requires, never the one used
- Coders cannot message each other: the prompt has the orchestrator pass on what one tells another

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
