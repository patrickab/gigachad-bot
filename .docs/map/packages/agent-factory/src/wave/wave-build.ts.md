# `packages/agent-factory/src/wave/wave-build.ts`

Drives a running wave while its tasks are written and built: starts tasks, runs reviews and orchestrator turns.

A wave is a group of coding tasks that share one branch; its orchestrator is the agent that writes and rules on those tasks. The wave's runner process looks here again and again until the wave can move on to its final review. Each look hands out finished review verdicts, starts tasks that are free to start, and launches task reviews and at most one orchestrator turn in the background, so a slow agent never holds up a start.

Consumes:
- The wave's folded log and its tasks' live states, read anew at each look
- The index of the waves around this one, handed down by the runner entry because views/ lies above wave; when it cannot be read the orchestrating wave blocks, `infra`
- The gate proof of the wave's base: no task starts before it passed
- The repository's factory settings, which say whether it keeps a changelog
- The message pools: each look at an orchestrated wave without a running turn fetches what waits for its orchestrator

Provides:
- One look at an orchestrating or building wave, answering whether to look again, wait for a poke or rest
- The ruling turn of the orchestrator on a blocked task, or with no task on the wave's own rejection or failed suites
- The orchestrator's turn on the disputed findings of a task's review or of the wave's, recorded as a `finding_ruling` event
- The decision when queued handoffs, syncs, messages and contract changes are worth waking the orchestrator for: with a complete plan a handoff that leaves nothing open is not, nor is a sync without a predicted conflict
- For a building wave that stands still: one relay turn of its orchestrator told why, then a logged `standstill` cause and a resting runner
- The commit message, changelog entry and user summary of a reviewed wave that has an orchestrator, recorded in its log before the merge; asked for again when a task other than a conflict's was done after they were recorded, and while the last record holds no commit message
- A note to the supervisor for each coder's question that a turn was given and nobody answered, once per question
- What woke the orchestrator for each orchestrating or relay turn, as a value beside the sentence it reads; a ruling's is decided in orchestrator.ts

Invariants:
- A building wave goes to review only when no orchestrator turn or task review is running, nothing was handed over or started in the look, and every wave it comes after has merged; a running map update does not hold it back; a retry of a blocked wave can send it there directly; it blocks, `conflict`, instead when a conflict task was cancelled and the branch lacks its commit, once per conflict
- A building wave whose tasks were all cancelled is cancelled and looked at again, not rested: the look at the final wave runs the plan stage
- Orchestrator turns are picked in a fixed order: the disputed findings of a task's review, a ruling on a blocked task, the orchestrating turn, a relay turn
- No turn is picked when the recorded stage differs from the look's stage: a turn that ended meanwhile may have moved the wave
- A look at an orchestrating wave does not block it on a failed proof, a failed launch or a source's conflict in a protected file; that is left to its building stage
- A ruling's closing is logged before the ruling event, so the plan report reads the closing as it stands after the ruling
- Failing to write these texts is logged and recorded, not thrown: the event keeps the entry written before (else empty), and the summary written before only while the wave's change is the same; the merge waits while they are written, and a wave that never got a commit message is held back by its merge
- After the gate proof passed and before tasks start, each look merges what the branch lacks of the waves it comes after; a new conflict there becomes a task first, one in a protected file blocks a building wave at once
- While a conflict's task is open no orchestrating turn is picked, and an orchestrating wave waits instead of resting; a message that wakes its orchestrator still gets a relay turn
- A plain pool message makes no turn due and goes with the next, but one of a coder gets a turn before the wave goes to review or its runner rests; a question, an answer or the owner's message starts a turn, also of a wave resting on its orchestrator's question, which then goes on resting
- While the pools cannot be reached the wave neither rests nor goes to its review, and a turn due by the log does not start; the stage's detail says so until they answer, for a turn held back and for a building wave whose tasks are all final
- The wave's log is read before the pools: an answer that closed the orchestrator's own question then lies in the inbox and makes a turn due before the coder's question behind it counts as left open
- A wave with an orchestrator does not rest on a standstill before that orchestrator was told of it, by a relay turn or a ruling on a task it names

Facts:
- A turn on a task review's disputed findings is picked only while that task rests `reviewing` in the reviewed round; its ruling event is written also without rulings, a turn cut short records none and runs again
- The ruling on a blocked task gets the findings of that task's last review that no ruling waived, each whole
- The standstill cause is logged once per standstill as a `building` stage event, and a further stage event without it is written once the wave goes on
- The wording of the wait for the gate proof is read back from past logs by the standstill figure, so it comes from `gateProofWaitDetail`
- A building wave blocks `infra` once a task rests blocked on a lost engine, naming the tasks lost at that look, so `waves.retry` can continue them; other coders go on, and no ruling turn follows
- The factory never answers a coder's question itself: one a turn left open is noted to the supervisor by a look without a turn due, not right after the turn, so a runner that died in between loses nothing
- An answered question without a pool message, contract changes and a slow test a coder repeats without a pass wake the orchestrator at once; handoffs that wake it wait until a decision nears, 10 minutes at most; syncs that wake it have no time limit
- Started tasks stacked on a cancelled task are cancelled too, with a note to the supervisor; the cancel is recorded before the call returns
- A turn that ends with a closing while the wave was given no task, the factory's conflict tasks not counted, keeps the wave orchestrating; the factory asks its own question unless an open one has no default, so a defaulted question alone cannot make the wave take turn after turn
- A goal changed during a turn keeps the wave orchestrating instead of letting it build on the old goal
- An orchestrating turn that changed files in its folder blocks the wave, even when it ended with a closing
- The event that begins the wait for unmerged waves, or else the review, says that the wave is built
- A wave held back writes the built event again only when no merge hold is open or a stage detail hides the wait, so a second hold after an added task is counted
- No coder's question is noted while the orchestrator has an open question of its own asked after it, whatever that one is about
- Every untold handoff wakes while the last closing does not say `plan_complete`; else only one with open points does
- An untold sync wakes only with a predicted conflict; `plan_complete` does not matter for it
- A handoff or sync that wakes nobody stays untold and holds nothing back, so a wave can go to its review with it untold; at a standstill it goes with the turn told of it

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/finding-rulings.ts`](finding-rulings.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`build`](#interface-build) | function | ×1 | ×1 | One look at a wave `orchestrating` or `building`. A failed launch blocks a building wave (an orchestrating one leaves… | `packages/agent-factory/src/wave/wave-build.ts:69-120` |
| [`recordChangelog`](#interface-recordChangelog) | function | ×1 | ×1 | Has the orchestrator write the commit message of its reviewed wave, its changelog entry (not where `factory.yaml` keeps… | `packages/agent-factory/src/wave/wave-build.ts:576-596` |
| [`rule`](#interface-rule) | function | ×1 | ×1 | One ruling turn of the plan's orchestrator on the block of `task` (null: the wave's rejection or failed suites),… | `packages/agent-factory/src/wave/wave-build.ts:544-549` |
| [`ruleOnReview`](#interface-ruleOnReview) | function | ×1 | ×1 | The orchestrator's turn on the disputed findings of `review`, recorded once it ended, also without a ruling. A turn cut… | `packages/agent-factory/src/wave/wave-build.ts:552-557` |
| [`relayReason`](#interface-relayReason) | function | ×0 | ×0 | Why the orchestrator of a building wave is woken for its `untold` items, null while they stay queued: a turn costs the… | `packages/agent-factory/src/wave/wave-build.ts:447-466` |

<a id="interface-build"></a>

**`build`** · `packages/agent-factory/src/wave/wave-build.ts:69-120` · function · ×1 files · ×1 uses

```ts
export async function build(fold: WaveFold, upstreams: readonly WaveUpstream[], surroundingsOf: SurroundingsOf): Promise<Next>
```

One look at a wave `orchestrating` or `building`. A failed launch blocks a building wave (an orchestrating one leaves
it to `building`); a standstill its orchestrator, if any, was told of makes the runner rest; an orchestrating wave that awaits the supervisor's answer rests until it comes.
`upstreams`: the wave's (`waveUpstreams`), read for this look.

<a id="interface-recordChangelog"></a>

**`recordChangelog`** · `packages/agent-factory/src/wave/wave-build.ts:576-596` · function · ×1 files · ×1 uses

```ts
export async function recordChangelog(fold: WaveFold, events: readonly WaveEvent[]): Promise<void>
```

Has the orchestrator write the commit message of its reviewed wave, its changelog entry (not where `factory.yaml` keeps
no changelog) and its summary for the user. Asked once, again after a further task merged into the wave's branch, one that
only resolved a conflict aside, and while its last answer holds no commit message: the texts describe the wave's own
change, and each turn costs the orchestrator's whole context.
- A failure is logged and only recorded: the entry is then the one written before, else `waveLanding`'s fallback; the
  summary written before stays while the wave's change is the same. Only a wave that never got a commit message is held
  back, by its merge (`waveCommitMessage`)
- Nothing for a wave without an orchestrator

<a id="interface-rule"></a>

**`rule`** · `packages/agent-factory/src/wave/wave-build.ts:544-549` · function · ×1 files · ×1 uses

```ts
export async function rule(fold: WaveFold, task: { id: string; key: string } | null, detail: string): Promise<void>
```

One ruling turn of the plan's orchestrator on the block of `task` (null: the wave's rejection or failed suites), recorded as a `ruling`
once it ended: what it left unruled then reaches the supervisor (`notify.ts`). A turn cut short runs again.
- Its `orchestration_done` closing goes in an `orchestrated` event before the `ruling`, so the plan report reads the closing
  as it stands after the ruling; a ruling without one leaves the earlier closing standing

<a id="interface-ruleOnReview"></a>

**`ruleOnReview`** · `packages/agent-factory/src/wave/wave-build.ts:552-557` · function · ×1 files · ×1 uses

```ts
export async function ruleOnReview(fold: WaveFold, review: WaveTaskReview | WaveFinalReview): Promise<void>
```

The orchestrator's turn on the disputed findings of `review`, recorded once it ended, also without a ruling. A turn cut short runs again.

<a id="interface-relayReason"></a>

**`relayReason`** · `packages/agent-factory/src/wave/wave-build.ts:447-466` · function · ×0 files · ×0 uses

```ts
export function relayReason(fold: WaveFold, states: TaskStates, events: readonly WaveEvent[], untold: UntoldItems, now = Date.now()): WakeUp | null
```

Why the orchestrator of a building wave is woken for its `untold` items, null while they stay queued: a turn costs the
whole session's context, and one that decides nothing is wasted.
- An answer to a question without a pool message or another wave's contract change wakes it at once: coders at work
  may build on what it changes
- So does a slow test a coder repeats without a pass: the coder goes on spending time until someone steps in
- Handoffs that need no decision (`wakingHandoffs`) and syncs without a predicted conflict (contract sync-notices) wake
  it neither now nor later: they go with the next turn, at a standstill the one told of it (`relayTurn`)
- The other handoffs and syncs wait until a decision nears: every task a pending one waits for has handed off (its gates and
  review still run, so the brief can change before it starts), or no coder is at work, so nothing else would wake it
- A coder at work whose task waited for such a handoff releases it: a predecessor that passed its review without
  reporting a handoff let the task start before any turn
- Such a handoff waits `HANDOFF_HOLD_MS` at most, a sync as long as it takes
