# `packages/agent-factory/protocol/read-only-shell.md`

Shared prompt fragment telling agents that may only read how they are allowed to use their shell.

The reviewer, scout, explainer, orchestrator, architect and planner get a shell to check things, not to change them. Nothing refuses a command of theirs for its text, so this wording and the put-back of a changed folder are what keep them from writing.

Consumes:
- The put-back of a changed reading folder after a read-only role's run (`src/agents/role-child.ts`), which it describes

Provides:
- What these roles must not run, and that changes to their folder are put back and can void the run
- How to run a command that needs installed dependencies: `factory borrow`, since these agents' folders hold none

Facts:
- Only the folder is put back: branch changes, writes elsewhere and ignored files stay
- A changed folder does not void a scout's or explainer's report, hence `can be voided` for named roles only
- The coder and committer do not get this text: the coder may write and the committer has no shell

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
