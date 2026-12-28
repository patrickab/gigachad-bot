# `genai-host/src/tools/workspace.ts`

The agent tools that have a thread's work reviewed and merged, hold that merge, or ask for a worktree to edit in.

Review and merge do for the agent what the buttons in the workspace menu do for the user. During a merge, and after one unless its review asked for a new worktree, a thread only reads the repository's main checkout and asks for a worktree when the user's task needs changed files.

Consumes:
- The backend's review, fixes, merge, hold, resume and worktree routes of the thread's workspace
- The shapes of a finding's answer and of a ruling on a finding from `agents/contracts`, which make up the input of `report_fixes`

Provides:
- Starting a review whose approval leads to the merge, and a direct merge without review and gates
- Reporting per finding of the latest review, by id, whether it was fixed, rejected or left open, and passing on the user's rulings on disputed findings
- The agent's plan for the work left after a reviewed merge
- Holding a merge that has not started, and lifting that hold
- A request for a worktree, in which the backend wakes the agent with the task it passed

Invariants:
- The backend (lib.threads.thread_workspaces) owns the review limits and carries on after each call
- A merge starts only after the agent's turn, because it deletes the agent's folder
- Role `coding` is granted these tools; factory agents have the factory's tool server, not this one
- The descriptions of the review, the direct merge and lifting a hold open with the rule to act only on the user's explicit request, since a merge may deploy; the worktree request's says the user's task is reason enough

Facts:
- Those rules, and that a ruling passed on is the user's own decision, are only text for the model: the code does not check what the user asked or decided
- `report_fixes` checks nothing here, such as whether every finding is named: it forwards the input to the backend
- Holding a merge does not stop a review under way, only the merge after it
- The input schema of the review requires a changelog entry and the plan for afterwards, but a call without them still goes through as empty, except that a review asking for a new worktree is refused without the plan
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
| [`workspaceTools`](#interface-workspaceTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/workspace.ts:54-195` |

<a id="interface-workspaceTools"></a>

**`workspaceTools`** · `genai-host/src/tools/workspace.ts:54-195` · constant · ×1 files · ×1 uses

```ts
export const workspaceTools: ToolFactory
```
