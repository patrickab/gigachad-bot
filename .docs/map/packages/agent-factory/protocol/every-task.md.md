# `packages/agent-factory/protocol/every-task.md`

Factory rules for task work on file headers, the hand-over and what the commit is made from.

Consumes:
- The tool `coder_done`

Provides:
- That every changed code file opens with a header of 1-3 sentences on what it does and how it behaves for its caller
- That each round of work ends with its own `coder_done`
- That the factory commits with that hand-over's bullets, title and changelog entry, and when title and entry are due

Facts:
- At the end of a turn the factory sends the agent back once for changed code files without a header
- Map notes and overviews are not the task's work

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
