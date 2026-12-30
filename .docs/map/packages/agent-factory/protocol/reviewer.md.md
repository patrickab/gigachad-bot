# `packages/agent-factory/protocol/reviewer.md`

Factory instructions for reviewers: what they are given, how to report a verdict and how to check a running app.

Consumes:
- The map's index, the reduced views of the changed files and their directories, and who uses and tests the changed exports outside the diff
- The review's worktree with the base commit in `$FACTORY_BASE`
- The tools `submit_verdict`, `notify_supervisor`, `intercom`, `app` and `browser`

Provides:
- That a coder's handoff and messages are claims to check, never a reason to drop a finding
- That a finding against a contract is also told with `notify_supervisor`
- How the task's title and the coder's bullets are judged as commit text, and who can still change each: a finding on them is high while the task has not merged
- How a user-visible wave is checked in its preview: exercise the behaviour, run its UI checks and read console and errors

Facts:
- A requirement or contract with two readings is asked of the orchestrator with the stricter one as default
- A task review runs no preview; `app` claims a running app where a check needs one
- A commit title the task started with and a plain display name draw no finding; a misleading started title is told with `notify_supervisor`

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
