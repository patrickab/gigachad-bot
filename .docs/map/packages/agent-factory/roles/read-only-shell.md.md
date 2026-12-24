# `packages/agent-factory/roles/read-only-shell.md`

Shared prompt fragment telling agents that may only read how they are allowed to use their shell.

The architect, orchestrator, reviewer and scout get a shell to check things, not to change them. Their role files include this one text, so the rule is worded the same for all four.

Consumes:
- Role files that name it among their context files

Provides:
- The statement that writing commands are refused before they run, with examples of what counts as writing
- How to run a command that needs installed dependencies: `factory borrow`, since these agents' folders hold none

Facts:
- This text only informs the agent: the refusal itself is done elsewhere, so editing the fragment changes no permission
- The coder and committer roles do not include it: the coder may write and the committer has no shell

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
