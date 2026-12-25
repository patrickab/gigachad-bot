# `packages/agent-factory/src/pi/supervisor-session.ts`

What a Pi session without a task gets: factory notices, the waves widget, scouts and the brainstorm

A supervisor session is one in which a user and an agent direct the factory instead of working on a task. This module keeps it informed while work runs in the background: notices reach the agent, and a widget above the editor shows the running waves and agents. It ends when the session is given a task of its own.

Consumes:
- The notifier's looks, for notices, the widget's data and whether the session's work is still open
- The session branch: the last assistant message's time and the cards still to be ruled on

Provides:
- The hooks the extension runs while the session holds no task, and the `/factory` verbs models, show and waves
- The `/factory-defaults` command
- The supervisor's `scout` tool and a `map_read` that starts hidden
- For an engine session (RPC mode) with open work of its own: a delivery record naming this process, so the tool server delivers once the process is gone

Invariants:
- A notice reaches the model only as its brief in a hidden message; the whole notice is a transcript entry Pi never sends to the model
- The widget exists only in the interactive terminal, not in RPC, JSON or print mode
- A terminal session writes no delivery record and removes one left for its id
- The delivery record outlives the process's shutdown; it goes when nothing is open or the session gets a task
- Every look that delivers widget data replaces the widget's input object: the built tree and table are reused by the input's identity

State:
- In memory per session: the notifier, the widget's data, the tree and table built from it, its folding and size, and the spinner timer

Facts:
- Taking the delivery back at the session's start is not awaited, since it may start the tool server; a failure goes to stderr
- The repository is resolved before the old notifier stops, so no wait lies between its stop and the new one's start
- The brainstorm tools are registered at the end of the turn that opened the brainstorm, so the next model request has them
- While a drawn line shows something working, a timer asks for a render every spinner frame (60 ms); the tree and agents table are built again only for a new look or a new second
- The widget's time is the start of the current second, so times of open work advance by exactly one second
- The count of cards to rule on is not part of the reused view: it is read when the widget is shown and applies at once
- Mouse events arrive only in Pi's fullscreen mode
- In a factory Pi it registers no scout, map tool or failure recording: the role's own modules do

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/base/models.ts`](../base/models.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/brainstorm-session.ts`](brainstorm-session.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](cards-tui.ts.md)
- [`packages/agent-factory/src/pi/defaults-command.ts`](defaults-command.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/pi/notifier.ts`](notifier.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](scout-tool.ts.md)
- [`packages/agent-factory/src/pi/task-detail-tui.ts`](task-detail-tui.ts.md)
- [`packages/agent-factory/src/stats/tool-failures.ts`](../stats/tool-failures.ts.md)
- [`packages/agent-factory/src/views/session-widget.ts`](../views/session-widget.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SUPERVISOR_VERBS`](#interface-SUPERVISOR_VERBS) | constant | ×1 | ×1 | The `/factory` verbs of a supervisor; every other verb is the task session's. | `packages/agent-factory/src/pi/supervisor-session.ts:35` |
| [`createSupervisorSession`](#interface-createSupervisorSession) | function | ×1 | ×1 | The supervisor session of `pi`; `scouts` is the extension's scout tracker. | `packages/agent-factory/src/pi/supervisor-session.ts:75-248` |
| [`SupervisorSession`](#interface-SupervisorSession) | interface | ×0 | ×0 | The supervisor session's part of the extension: `pi/index.ts` runs its hooks while the session holds no task. | `packages/agent-factory/src/pi/supervisor-session.ts:63-72` |

<a id="interface-SUPERVISOR_VERBS"></a>

**`SUPERVISOR_VERBS`** · `packages/agent-factory/src/pi/supervisor-session.ts:35` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_VERBS: readonly string[]
```

The `/factory` verbs of a supervisor; every other verb is the task session's.

<a id="interface-createSupervisorSession"></a>

**`createSupervisorSession`** · `packages/agent-factory/src/pi/supervisor-session.ts:75-248` · function · ×1 files · ×1 uses

```ts
export function createSupervisorSession(pi: ExtensionAPI, scouts: ScoutTracker): SupervisorSession
```

The supervisor session of `pi`; `scouts` is the extension's scout tracker.

<a id="interface-SupervisorSession"></a>

**`SupervisorSession`** · `packages/agent-factory/src/pi/supervisor-session.ts:63-72` · interface · ×0 files · ×0 uses

```ts
export interface SupervisorSession
```

The supervisor session's part of the extension: `pi/index.ts` runs its hooks while the session holds no task.
