# `packages/agent-factory/scripts/compare-ways.ts`

Trial script that runs one plan with its agents as engine threads on real models and checks how they did.

It shows from the factory's own records whether thread agents succeed and what they use, which the scenario tests cannot with their faked model. Directed probes try single behaviours of thread agents without a whole plan.

Consumes:
- A real Pi, real models and the logins of the owner's agent dir, linked and never copied
- For the diff probe: Pi cuts the middle of a tool server's answer above 20 KB and names a file with the full text

Provides:
- Runs, directed probes and a printed comparison with one line per check
- Exit code 1 when a check failed, 0 when checks are only passed, `not shown` or `not recorded`

Facts:
- A run costs money and takes long, so it is meant to be started detached
- The run and each probe have their own root with their own agent dir, engine state and memory stores; an existing root is refused
- The factory and harness-bridge must not be edited while a run goes on: its processes run from this checkout
- The tools probe keeps its second wave queued by leaving the first wave's coder waiting on its question, so no added task ever starts
- The tools probe's order check reads `not shown` unless the first message with write calls holds all of them in the written order
- The plan store of the tools probe must be created with a `run` directory, or contract writes fail
- A contract fact path ending in .md is read by memory-store as a document, so the probe's fact paths have no extension
- A role with no shell result above the compaction limit passes the compaction check; one with no shell result at all is `not shown`

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../src/agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../src/agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../src/agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../src/agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../src/agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../src/agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/answers.ts`](../src/answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../src/base/config.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../src/base/run-facts.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../src/base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../src/base/util.ts.md)
- [`packages/agent-factory/src/core.ts`](../src/core.ts.md)
- [`packages/agent-factory/src/pool/launch-record.ts`](../src/pool/launch-record.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../src/task/reviewer.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../src/wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../src/wave/orchestrator.ts.md)
