# `packages/agent-factory/src/pi/supervisor-session.ts`

The extension's supervisor part: the notifier that delivers factory notices into a Pi session, and the waves widget.

A notice is delivered inside the Pi process that runs this extension: a transcript entry plus a hidden custom message sent with `triggerTurn` when one needs an answer. Without the extension loaded (or its process alive) no notice reaches the session.

Consumes:
- notifier.ts (notices.pending looks)
- Pi ExtensionAPI

Provides:
- createSupervisorSession: sessionStart starts the notifier with origin = Pi session id

Invariants:
- origin is ctx.sessionManager.getSessionId(), the same id the CLI declares waves with (PI_SESSION_ID)
- A notice is claimed (notified.jsonl) before it is sent; a notice sent into a streaming turn is queued by Pi's sendMessage (steer) and never retried by the factory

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
| [`SUPERVISOR_VERBS`](#interface-SUPERVISOR_VERBS) | constant | ×1 | ×1 | The `/factory` verbs of a supervisor; every other verb is the task session's. | `packages/agent-factory/src/pi/supervisor-session.ts:34` |
| [`createSupervisorSession`](#interface-createSupervisorSession) | function | ×1 | ×1 | The supervisor session of `pi`; `scouts` is the extension's scout tracker. | `packages/agent-factory/src/pi/supervisor-session.ts:69-237` |
| [`SupervisorSession`](#interface-SupervisorSession) | interface | ×0 | ×0 | The supervisor session's part of the extension: `pi/index.ts` runs its hooks while the session holds no task. | `packages/agent-factory/src/pi/supervisor-session.ts:57-66` |

<a id="interface-SUPERVISOR_VERBS"></a>

**`SUPERVISOR_VERBS`** · `packages/agent-factory/src/pi/supervisor-session.ts:34` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_VERBS: readonly string[]
```

The `/factory` verbs of a supervisor; every other verb is the task session's.

<a id="interface-createSupervisorSession"></a>

**`createSupervisorSession`** · `packages/agent-factory/src/pi/supervisor-session.ts:69-237` · function · ×1 files · ×1 uses

```ts
export function createSupervisorSession(pi: ExtensionAPI, scouts: ScoutTracker): SupervisorSession
```

The supervisor session of `pi`; `scouts` is the extension's scout tracker.

<a id="interface-SupervisorSession"></a>

**`SupervisorSession`** · `packages/agent-factory/src/pi/supervisor-session.ts:57-66` · interface · ×0 files · ×0 uses

```ts
export interface SupervisorSession
```

The supervisor session's part of the extension: `pi/index.ts` runs its hooks while the session holds no task.
