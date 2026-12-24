# `packages/agent-factory/src/workspace/workspace-land-runner.ts`

Background process that lands one workspace on its target branch and then follows the full checks to their end.
Entry: Detached process of one workspace landing

Landing takes longer than the call that asks for it, so the start and the resume of a landing spawn this process with the workspace's id. It outlives a successful landing: it goes on until the full run of the landed commit has ended. After a refused landing, or in a repository without `merge_gates`, there is no full run to follow.

Consumes:
- One command-line argument: the workspace id
- The land job's lock, which its starter hands over

Provides:
- The end of a landing: recorded result, then the recorded full run

Facts:
- The job's lock is given up only after the full run, long after the workspace already reads as landed

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](workspace-land.ts.md)
