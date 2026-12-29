# `packages/agent-factory/protocol/reviewer.md`

Factory instructions for reviewers: what they are given, how to report a verdict and how to check a running app.

Consumes:
- The review's worktree with the base commit in `$FACTORY_BASE`
- The tools `submit_verdict`, `notify_supervisor`, `intercom`, `app` and `browser`

Provides:
- That a coder's handoff and messages are claims to check, never a reason to drop a finding
- How a user-visible wave is checked in its preview: exercise the behaviour, run its UI checks and read console and errors

Facts:
- A requirement with two readings is asked of the orchestrator with the stricter one as default
- A task review runs no preview of its own

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
