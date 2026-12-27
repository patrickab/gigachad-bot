# `packages/agent-factory/src/pi/supervisor-session.ts`

What a Pi session without a task gets: factory notices, the waves widget, scouts and the brainstorm

A supervisor session is one in which a user and an agent direct the factory instead of working on a task. This module keeps it informed while work runs in the background: notices reach the agent, and a widget above the editor shows the running waves and agents. It ends when the session is given a task of its own.

Consumes:
- The notifier's looks, for notices, the widget's data, open work and errors
- The session branch: the last assistant message's time and the cards still to be ruled on
- The delivery records of the tool server, by which an engine session's notices are delivered outside its process

Provides:
- The hooks the extension runs while the session holds no task, and the `/factory` verbs models, show and waves
- The `/factory-defaults` command
- The supervisor's `spawn_subagent` tool, a hidden stand-in for `map_read`, a `factory_message` that starts hidden, and the recording of its failed tool calls
- A faulty agent definition that keeps `spawn_subagent` from being registered, shown to the user at each supervisor session start, on stderr without a UI
- Each distinct error message of the notifier shown to the user once per session start, on stderr without a UI
- For an engine session (RPC mode), a record that this process delivers while work it started is open

Invariants:
- A notice reaches the model only as its brief in a hidden message; the whole notice is a transcript entry Pi never sends to the model
- The widget exists only in the interactive terminal, not in RPC, JSON or print mode
- Every look that draws replaces the widget's input object: the built tree and table are reused by the input's identity
- A terminal session drops a delivery record left for its id: it is served by its own process only
- `end` drops the delivery record; `shutdown` keeps it, so the tool server takes over

State:
- In memory per session: the notifier, the engine session id whose record it keeps, the errors shown, the widget's data, the tree and table built from it, its folding and size, and the spinner timer

Facts:
- The UI is read from Pi's context when the notifier starts: the context throws on access once the session is replaced
- `shutdown` waits for the notifier's stop, which is bounded; `end` does not wait
- The repository is resolved before the old notifier stops, so no wait lies between its stop and the new one's start
- Taking the delivery back at session start is not awaited: it may start the tool server
- The brainstorm tools are registered at the end of the turn that opened the brainstorm, so the next model request has them
- While a drawn line shows something working, a timer asks for a render every spinner frame (60 ms); the tree and agents table are built again only for a new look or a new second
- The widget's time is the start of the current second, so times of open work advance by exactly one second
- The count of cards to rule on is not part of the reused view: it is read when the widget is shown and applies at once
- Mouse events arrive only in Pi's fullscreen mode
- A pool message goes through `session-messages.ts` and is delivered only once the stored session holds it; a notice is delivered as soon as it was handed to Pi
- The notifier's stop begins before the messages under way are given up, so their failure is not shown as an error
- The widget's row builder, the detail window and the brainstorm code are imported when first needed: a static import of any of them makes every session load most of the factory at its start
- A look with no work, agent, brainstorm, workspace or card to rule on loads no row builder and draws nothing; the import can outlast the session, so a look is drawn only when its session is still the one shown

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/notifier.ts`](../actions/notifier.ts.md)
- [`packages/agent-factory/src/actions/spawn-subagent-tool.ts`](../actions/spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/agents/subagents.ts`](../agents/subagents.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/models.ts`](../base/models.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/brainstorm-session.ts`](brainstorm-session.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](cards-tui.ts.md)
- [`packages/agent-factory/src/pi/defaults-command.ts`](defaults-command.ts.md)
- [`packages/agent-factory/src/pi/pool-tool.ts`](pool-tool.ts.md)
- [`packages/agent-factory/src/pi/session-messages.ts`](session-messages.ts.md)
- [`packages/agent-factory/src/pi/spawn-subagent-tool.ts`](spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/pi/task-detail-tui.ts`](task-detail-tui.ts.md)
- [`packages/agent-factory/src/pi/tool-failures.ts`](tool-failures.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/views/session-widget.ts`](../views/session-widget.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SUPERVISOR_VERBS`](#interface-SUPERVISOR_VERBS) | constant | ×1 | ×1 | The `/factory` verbs of a supervisor; every other verb is the task session's. | `packages/agent-factory/src/pi/supervisor-session.ts:45` |
| [`createSupervisorSession`](#interface-createSupervisorSession) | function | ×1 | ×1 | The supervisor session of `pi`; `scouts` is the extension's scout tracker. | `packages/agent-factory/src/pi/supervisor-session.ts:129-371` |
| [`SupervisorSession`](#interface-SupervisorSession) | interface | ×0 | ×0 | The supervisor session's part of the extension: `pi/index.ts` runs its hooks while the session holds no task. | `packages/agent-factory/src/pi/supervisor-session.ts:115-126` |

<a id="interface-SUPERVISOR_VERBS"></a>

**`SUPERVISOR_VERBS`** · `packages/agent-factory/src/pi/supervisor-session.ts:45` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_VERBS: readonly string[]
```

The `/factory` verbs of a supervisor; every other verb is the task session's.

<a id="interface-createSupervisorSession"></a>

**`createSupervisorSession`** · `packages/agent-factory/src/pi/supervisor-session.ts:129-371` · function · ×1 files · ×1 uses

```ts
export function createSupervisorSession(pi: ExtensionAPI, scouts: Pick<ScoutTracker, "call" | "waiting">): SupervisorSession
```

The supervisor session of `pi`; `scouts` is the extension's scout tracker.

<a id="interface-SupervisorSession"></a>

**`SupervisorSession`** · `packages/agent-factory/src/pi/supervisor-session.ts:115-126` · interface · ×0 files · ×0 uses

```ts
export interface SupervisorSession
```

The supervisor session's part of the extension: `pi/index.ts` runs its hooks while the session holds no task.
