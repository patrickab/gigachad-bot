# `packages/agent-factory/protocol/task-agent.md`

Factory instructions for an agent working on one task: whom to ask, what to settle itself and which files to touch.

Consumes:
- The task's contracts and map views in its first message
- The tools `intercom`, `write`, `edit` and `coder_done`

Provides:
- When to ask the partner and when to take the conservative choice and name it
- The limits of a task: no edits of manifests or lockfiles, no touching the user's services, files written only with the file tools
- What to do at the output limit: report to the partner, and at the hard limit hand over at once

Facts:
- An `ask` without a `default` pauses the task until the answer
- Map notes and overviews are updated by the factory at the wave's review, so a task writes map pages only when asked

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
