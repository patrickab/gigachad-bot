# `packages/agent-factory/src/wave/wave-runner.ts`

The background process that drives one wave, stage by stage, until nothing is left to do or someone must decide.
Entry: The wave runner process: `bun wave-runner.ts <wave id>`, spawned detached by a poke of the wave

A wave is a group of tasks built, reviewed and merged together. A poke starts this process when no other one drives the wave; it then looks at the wave's log again and again and runs the step its stage asks for: start, orchestrate and build, review, merge and what follows the landing. It also pokes the waves that come after this one, whose own runners start them, reports moves of its repository target so that a background run syncs the branches below, and lands the finished plan.

Consumes:
- The wave's log, which decides the next step; the poke marker only wakes the loop
- The wave's change marker, rewritten by every append: it tells a running review when to read the log again
- The wave's lock, taken here or handed over by the poke that spawned the process (waited for up to 10 s)
- The plan, stats and views areas above wave/: as the process's composition root it calls their functions itself or hands them to the stage modules, which lie below them

Provides:
- One runner per wave: it holds the wave's lock while it drives and exits 0 when another process holds it
- Each look, whatever the stage, first completes the cancels asked for the wave's tasks whose caller died; a failed one is logged and stays asked for
- A review that has its tip starts the wave's map update beside it; one asked for while another runs follows it, of several only the last, and none begins once the runner stops
- A wave blocked by gates is retried once the first passing gate proof of its repository target's or its own target's tip ended after the block
- The upstreams are read once per look and handed to the step; a cancelled or deleted one is noted to the supervisor once and never ends the wave
- A final review's rejection that was recorded without a stage change gets the orchestrator's ruling on its disputed findings, and the look after it moves the stage by what is left, also in a new runner
- A final wave without its kept figures records them on a later look: the runner waits while a transcript is out of reach; on any other failure it logs once and rests
- Limits its steps ran into are recorded as timeout events in the wave's log
- Keys of `factory.yaml` the process ignores, because its release is not the current one, are noted to the supervisor
- A report of its repository target as moved when that target or, while the wave takes merges, its own branch has another tip than at this runner's last report
- One `plan_failed` note to the supervisor when the plan stage of a final wave misses a record, such as the plan's in the brainstorm
- One note to the supervisor per stage event when a ruling on the wave waits only for the unreachable message pools; the runner looks again until it can rule
- One hint to the message pools, on its first look at an ended orchestrated wave, that undelivered messages to its orchestrator go back now; a failure is only logged

Invariants:
- A stopping runner records no stage change of an orchestrate, build, review or merge step except a landed merge, so the next runner repeats that step from its start: every step must be repeatable
- The poke marker is cleared before the log is read and checked again after the lock is released, else a poke in between is lost
- The runner does not rest while a background job (orchestrator turn, task review, map update) runs, and awaits those jobs before it exits
- What follows a landing (`followWaveLanding` of wave-review.ts) comes after the wave's merge event is written: that event is what makes the landed commit count as green without a proof
- While a review runs, the change marker is stamped before the log is read, and a failed read keeps no stamp: else a stage change can stay unseen until the timed reread

State:
- Nothing of its own on disk: progress lives in the wave's log; the stopping flag, command runner and jobs live in wave-process.ts
- The tips last reported as moved, that recording the kept figures failed, and the map update asked for and not yet begun live in memory for one run of the process

Facts:
- The wait of a ruling is a note and no stage detail: a new stage event would start the block anew for `awaitsWaveRuling`
- A report starts a process, so it is made only on a changed tip, not on every step; a sync that moved the wave's own branch causes one more, which finds nothing to merge
- A step that throws is logged and tried again after the next poke or poll; it ends the process only when the wave's own record is gone, whatever the error was
- A map update that throws is only logged, so the one asked for meanwhile still begins
- After a record missing in the plan stage the final wave rests instead of polling; a later poke runs the plan stage again, and the same text is noted once
- A failed report of a move, green-target retry or plan report is only logged and never stops the wave's own step
- While the final review runs, the change marker is looked at every 250 ms and the log read when it differs, else every 45 s for a marker that was not written; a lasting failure to read is logged once; the running commands are killed once the wave leaves the reviewing stage or is removed
- The orchestrator's changelog entry is written at the start of the merging stage, before the merge itself
- A final wave waits instead of resting while its plan's landing is held up by uncommitted files in the target's checkout, because nothing would poke it
- FACTORY_WAVE_POLL_MS changes the 10 s poll and is meant for tests only
- The waves linked to a built wave, also of other plans, are poked once per runner, again when a poke failed and on each look at the final wave, so a runner that died before its poke loses nothing
- A built wave's moved branch is reported beside the repository target, for the waves that have it as a source
- A built wave held back by an upstream waits at the stage building: a look at reviewing or merging that finds one holding sends it back there
- A stopping runner aborts its wait for the plan-records lock, since the process that stops it may hold that lock

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](../plan/plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/wave/finding-rulings.ts`](finding-rulings.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](wave-map-update.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)

## Imported by

- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](../workspace/runner-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runWave`](#interface-runWave) | function | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-runner.ts:357-394` |
| [`startMapUpdate`](#interface-startMapUpdate) | function | ×0 | ×0 | Has scouts update the stale pages of the wave's own change; nothing waits for them and the wave does not change by it. | `packages/agent-factory/src/wave/wave-runner.ts:210-221` |

<a id="interface-runWave"></a>

**`runWave`** · `packages/agent-factory/src/wave/wave-runner.ts:357-394` · function · ×0 files · ×0 uses

```ts
export async function runWave(id: string): Promise<number>
```

<a id="interface-startMapUpdate"></a>

**`startMapUpdate`** · `packages/agent-factory/src/wave/wave-runner.ts:210-221` · function · ×0 files · ×0 uses

```ts
export function startMapUpdate(fold: WaveFold, upstreams: readonly WaveUpstream[]): void
```

Has scouts update the stale pages of the wave's own change; nothing waits for them and the wave does not change by it.
