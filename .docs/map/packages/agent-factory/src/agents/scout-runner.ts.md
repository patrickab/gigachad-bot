# `packages/agent-factory/src/agents/scout-runner.ts`

Background process that carries out one scout: waits its turn, runs the agent and saves its report.
Entry: Detached process of one scout: `bun scout-runner.ts <scout dir>`

A scout is a read-only agent that explores a repository for a caller and writes the repository map as it goes; one that judges findings writes nothing. Starting a scout spawns this process detached, so it outlives the caller's turn. It runs the agent on a snapshot of the caller's folder, or on the commit the request named, and ends the scout as done, failed or cancelled.

Consumes:
- The scout's declaration in its directory: its role, parameters (a report form and `reads` among them) and the name of its answer's contract
- The git ref holding the commit of the scout's folder: a snapshot of the caller's folder, uncommitted files included, or the named commit
- The wave of the caller, itself or through its task, for the scout's run facts
- The report the thread hands over with `submit_report`; where the declaration names a contract, the same call carries the `answer`

Provides:
- `report.md` with the agent's report, followed by a MEMORY section of the map entries it wrote unless the caller gave a report form
- `answer.json` with the answer as handed over, where a contract was named
- A final scout state, also when the run throws
- A brief with the map at the declared commit (index, views of the directories the scout may write and of its `reads`), concern, questions, length budget and the caller's report form

Invariants:
- At most `SCOUT_LIMIT` scouts of one caller run at a time; counting and taking a place happen under the caller's queue lock
- A scout whose answer contract is `finding_outcomes` is offered neither `map_write` nor `report_finding`
- The runner deletes the snapshot ref when its work ends, after an error or a cancel too; a runner that is killed outright leaves the ref behind
- The MEMORY section comes from the log of accepted map writes, never from the model
- The answer and the report are written before the state becomes `done`

State:
- `prompt.md`, `report.md`, `answer.json` and the session folder inside the scout's directory

Facts:
- A stored scout of the former role `explainer` is refused and recorded `failed`
- A settled run without an accepted report counts as failed, with the refusal or a changed folder named as the reason; final message text is not the report
- A scout at a named commit is briefed to write the notes its concern asks for; one on a folder snapshot to write the note of every file it reads
- A stop signal alone does not end the wait for a free place: the wait ends when the scout's state is final, which a cancel records first
- The brief is sent as the message itself; `prompt.md` is only the record
- The map in the brief is read at the declared commit; for a snapshot and a caller other than a task it lacks the untracked files the folder also holds
- When the calling task is gone, the scout's run facts carry no wave instead of failing

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](map-use.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](prompts.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/agents/subagents.ts`](subagents.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`scoutBrief`](#interface-scoutBrief) | function | ×0 | ×0 | The scout's brief: the parts of the declaration that its role's first message names, filled with the map at its… | `packages/agent-factory/src/agents/scout-runner.ts:66-76` |

<a id="interface-scoutBrief"></a>

**`scoutBrief`** · `packages/agent-factory/src/agents/scout-runner.ts:66-76` · function · ×0 files · ×0 uses

```ts
export async function scoutBrief(declaration: ScoutDeclaration, root: string): Promise<ComposedPrompt & { delivered: MapUseTarget[] }>
```

The scout's brief: the parts of the declaration that its role's first message names, filled with the map at its declaration's commit (the index, the
directories it may write and its `reads`), concern, numbered questions and the report
budget of its length with the caller's report form; and the map views it delivered.
