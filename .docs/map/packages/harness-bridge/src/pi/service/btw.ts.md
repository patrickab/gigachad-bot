# `packages/harness-bridge/src/pi/service/btw.ts`

Asks a Pi session's model a side question with the session's whole context, without adding to its conversation.

Lets an app get a commit message, a title or a handoff of the work from the agent that did it, cheaply, because the context is already in the provider's prompt cache. The session's own Pi process asks the model through the engine's extension; this module sends it the question and turns the answer into a result.

Consumes:
- The engine's Pi extension, which asks the model and writes the answer to a file
- The shared session state, for the running Pi process or a newly started one

Provides:
- The side question and, through it, the handoff of the Pi engine
- The answer's token usage, which no turn or session counts

Invariants:
- The writer lock is held only while an idle session's Pi process is started, or checked against the session file when one runs, so a turn can start while the question is answered

State:
- One answer file per question under `btw/` in the state directory, removed once read; leftovers are deleted when the service starts

Facts:
- A model that calls a tool instead of answering gives `failed` with `tool_call`; the question tells it not to, and the tool never runs
- A Pi process that ends while it answers (idle close, a new setup, a crash) gives `failed`, not a rejection
- A schema that does not compile, an unknown session, a session open in another Pi and a launch that cannot be prepared reject the call instead; a Pi command that cannot be run gives `failed`
- An answer cut off early fails with `error`, also when text had arrived

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/piExtension.ts`](../piExtension.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/structuredOutput.ts`](../structuredOutput.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BTW_METHODS`](#interface-BTW_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/btw.ts:24` |
| [`BtwInput`](#interface-BtwInput) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/btw.ts:26` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/btw.ts:42` |

<a id="interface-BTW_METHODS"></a>

**`BTW_METHODS`** · `packages/harness-bridge/src/pi/service/btw.ts:24` · constant · ×1 files · ×1 uses

```ts
export const BTW_METHODS
```

The service method of the `Engine` operation of the same name.

<a id="interface-BtwInput"></a>

**`BtwInput`** · `packages/harness-bridge/src/pi/service/btw.ts:26` · type · ×1 files · ×2 uses

```ts
export type BtwInput
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/btw.ts:42` · unknown · ×1 files · ×1 uses
