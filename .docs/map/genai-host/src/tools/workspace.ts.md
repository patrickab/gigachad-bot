# `genai-host/src/tools/workspace.ts`

The agent tools that have a thread's finished work reviewed and merged, merged at once, or its coming merge held.

They do for the agent what the buttons in the workspace menu do for the user. The backend owns the limits and carries on after the call: a review's result comes back to the agent by itself, and a merge starts once the agent's turn has ended. Because a merge can thus follow by itself, the agent can also stop it when the user objects.

Consumes:
- The backend's review, merge and hold of the workspace the thread works in

Provides:
- Starting a review whose approval leads to the merge, and a direct merge without review and gates
- The agent's plan for the work left after a reviewed merge, with which the backend wakes it once merged
- Holding a merge that has not started; nothing merges then until it is asked for again
- The agent's changelog entry of its work, handed over with a review or a direct merge

Invariants:
- The descriptions of the review and the direct merge open with the rule to act only on the user's explicit request, since a merge may deploy

Facts:
- That rule is only text for the model: the code does not check that the user asked
- Holding a merge does not stop a review under way, only the merge after it
- The input schema requires a changelog entry and the plan for afterwards, but a call without them still goes through as empty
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
| [`workspaceTools`](#interface-workspaceTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/workspace.ts:39-109` |

<a id="interface-workspaceTools"></a>

**`workspaceTools`** · `genai-host/src/tools/workspace.ts:39-109` · constant · ×1 files · ×1 uses

```ts
export const workspaceTools: ToolFactory
```
