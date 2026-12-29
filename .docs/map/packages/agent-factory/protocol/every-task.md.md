# `packages/agent-factory/protocol/every-task.md`

Factory rules for task work on header comments of changed files and on when to hand over.

Consumes:
- The tools `coder_done` and `commit_message`

Provides:
- That every changed code file opens with a header of 1-3 sentences on what it does and how it behaves for its caller
- That each round of work ends with its own `coder_done`, and `commit_message` is called only when asked

Facts:
- At the end of a turn the factory sends the agent back once for changed code files without a header
- Map notes and overviews are not the task's work

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
