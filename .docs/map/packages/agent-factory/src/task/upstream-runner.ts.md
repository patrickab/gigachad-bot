# `packages/agent-factory/src/task/upstream-runner.ts`

Script that brings what other hosts landed into a repository's local branch, for a host catching up.
Entry: Command that syncs a repository's branch with its upstream on a catching-up host

It is run as `bun upstream-runner.ts <repo> <branch>`; its header names `redeploy.sh catch-up` as the user. It prints the branch's commit, or prints the problem and exits 1.

Consumes:
- The repository's factory config on that branch and the workspace landing gates, run on a merge of both sides

Provides:
- An updated local branch whose dependents are told when it moved

Facts:
- Nothing is pushed here: a later push checks the merge again with its own landing's gates
- Dependents are told of a moved branch also when the package install then failed and the script exits 1

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](upstream.ts.md)
