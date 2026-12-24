# `genai-host/src/tools/workspace.ts`

The agent tools that have a thread's work reviewed and merged, hold that merge, or ask for a worktree to edit in.

Review and merge do for the agent what the buttons in the workspace menu do for the user. The backend owns the limits and carries on after the call: a review's result comes back to the agent by itself, and a merge or a requested worktree follows once the agent's turn has ended. During a merge, and after one unless its review asked for a new worktree, a thread only reads the repository's main checkout; from there the agent asks for a worktree when the user's task needs changed files.

Consumes:
- The backend's review, merge, hold and worktree request of the workspace the thread works in

Provides:
- Starting a review whose approval leads to the merge, and a direct merge without review and gates
- The agent's plan for the work left after a reviewed merge, with which the backend wakes it once merged
- Holding a merge that has not started, and lifting that hold while the review runs
- A request for a worktree, in which the backend wakes the agent with the task it passed
- The agent's changelog entry of its work, handed over with a review or a direct merge

Invariants:
- The descriptions of the review, the direct merge and lifting a hold open with the rule to act only on the user's explicit request, since a merge may deploy
- The worktree request's description says the opposite: the user's task is reason enough, no further word is needed

Facts:
- Both rules are only text for the model: the code does not check what the user asked
- The tools are offered whether or not the thread is reading: the backend refuses a worktree request of one that is not
- Holding a merge does not stop a review under way, only the merge after it
- The input schema requires a changelog entry and the plan for afterwards, but a call without them still goes through as empty, except that a review asking for a new worktree is refused without the plan
- The merge waits for the end of the turn because it deletes the folder the agent works in
- A refusal by the backend becomes the tool's error result; other errors are thrown

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/backend.ts`](backend.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`workspaceTools`](#interface-workspaceTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/workspace.ts:41-162` |

<a id="interface-workspaceTools"></a>

**`workspaceTools`** · `genai-host/src/tools/workspace.ts:41-162` · constant · ×1 files · ×1 uses

```ts
export const workspaceTools: ToolFactory
```
