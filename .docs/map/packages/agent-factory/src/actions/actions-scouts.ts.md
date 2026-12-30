# `packages/agent-factory/src/actions/actions-scouts.ts`

Actions to send a scout, a read-only agent that does one task, and to read its report

A scout is a small agent that explores a repository so its caller does not have to read much source. The file works out who is calling and for which plan or wave, hands the task to the scout domain, and notifies the supervisor when a scout ends, unless a waiting call already answered it the report.

Consumes:
- The caller, plan and wave settings found from the working directory and session
- The entries of the subagent types: the start's parameters and the part of its help that describes each type
- The report's section names, shared with the scout's prompt
- The calling scout's id in the process environment; for a scout on Pi the command line puts it there from the assignment file
- The log of sent notices, in which a waited report's notice is claimed

Provides:
- A scout's state and report, at once or after waiting for it
- A scout started by `type` with a `task`, an optional `tier` and the type's `params`
- An optional `answer`, the name of an agent contract: the agent also hands over a value of it, answered as `scout.answer`
- The paths of a start's `params.reads` that do not exist, in the answer and its card; a blank or repeated path is refused as invalid
- The `answer` parameter in the listing of `scouts.start`, by which `repo-map populate` tells whether the factory takes typed answers
- A notice carrying the head of the report (result and answers), or the whole report where the caller gave a report form

Invariants:
- A start is refused when the scout id is in the environment of the process that runs the action: a scout starts no scout
- A waited call claims the scout's notice only when it answers an ended or interrupted scout to the session that started it; a timed out or aborted wait, another session or a call without a session leaves the notice due

Facts:
- A call joins a queued or running scout with the same map, type, task, `answer` contract and report form; the new caller's `tier` and other params are then not used, apart from `wait`, and its `reads` are only checked
- The start's help is built when read and names a faulty agent definition instead of failing
- Waiting ends after 15 minutes at the latest and answers what was written so far
- A read without `wait` claims nothing, even when it answers the report
- The notifier can still claim the notice while a call waits; the waiting call then answers the report as well
- A report without a recognised head section before a later one is sent whole; section names match despite markdown marks
- Only scouts started by a session make a notice, not those of factory agents

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](../agents/prompts.ts.md)
- [`packages/agent-factory/src/agents/reads.ts`](../agents/reads.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/subagents.ts`](../agents/subagents.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/notified.ts`](../notify/notified.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](../wave/scout-caller.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SCOUTS`](#interface-SCOUTS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-scouts.ts:77-141` |

<a id="interface-SCOUTS"></a>

**`SCOUTS`** · `packages/agent-factory/src/actions/actions-scouts.ts:77-141` · constant · ×0 files · ×0 uses

```ts
export const SCOUTS
```
