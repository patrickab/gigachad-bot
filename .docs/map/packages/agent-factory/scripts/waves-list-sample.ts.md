# `packages/agent-factory/scripts/waves-list-sample.ts`

Prints a realistic sample of the factory's progress listing as JSON, for the tests of apps that display it.
Entry: Command that prints a sample waves listing for other repositories' tests

Apps such as gigachad-bot draw a panel from the factory's listing of waves (planned sets of tasks). Their tests can run this script to get an answer made by the factory's own code, so a mismatch with their types shows up; gigachad-bot's own tests use the committed samples of `src/answer-samples.ts` instead. It fills a temporary home with invented plans, waves and tasks, asks the real core for the listing and prints it.

Consumes:
- The factory's own functions for writing plans, brainstorms, waves and tasks
- Pi's session file format, which it imitates by hand for the agents' costs and states

Provides:
- One full listing for a session with an open plan, a landed plan and a task outside a wave; its `orchestrators`, `plans` and `workspaces` lists are empty: the script seeds no plan agent and no workspace, and writes no agent record for the orchestrator and reviewer sessions it makes up

Invariants:
- It never touches a real home: all home variables point into a temporary directory before any factory module is imported
- It imports no test kit, as those import the Bun test module and register hooks

State:
- A temporary home with a git repository and stores, removed at the end

Facts:
- Every `FACTORY_` variable of the caller is dropped, so that no agent role leaks in
- The `agent-worktree` program is taken off PATH, else plan worktrees would be created outside the temporary directory
- Ids and times are new on every run, so the output cannot be compared byte by byte

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../src/answers.ts.md)
- [`packages/agent-factory/src/core.ts`](../src/core.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../src/plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../src/plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../src/plan/plan-store.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../src/task/tasks.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../src/wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](../src/wave/wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../src/wave/wave-store.ts.md)
