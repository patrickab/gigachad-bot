# `packages/agent-factory/protocol/coder.md`

Factory instructions for coders on tests, gates and where scratch files go.

Consumes:
- The task's `Tests` list and the `factory slot` command for running a test

Provides:
- That the factory, not the coder, runs the gates and commits, and checks that each named test file is in the change
- That scratch files go into the never-committed `.factory-scratch/` of the worktree

Facts:
- At a task's merge only the test files the coder changed are run
- An ask that pauses a coder commits its worktree, so `git diff HEAD` no longer shows the earlier work

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
