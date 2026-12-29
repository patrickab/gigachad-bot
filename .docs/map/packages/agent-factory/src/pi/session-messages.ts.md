# `packages/agent-factory/src/pi/session-messages.ts`

Puts factory notices and messages into the user's Pi session and tells when each one is safely stored there.

A message for a running agent only waits in Pi's memory until the agent's next step, so it can get lost without Pi saying so. This file watches the stored session, gives lost messages again and reports delivery only once the session holds them.

Consumes:
- Pi's session entries and session file
- The entry type of context injected by the engine, which must equal the one in harness-bridge's Pi extension

Provides:
- A word to the user, on stderr in a session without a UI
- A notice as a transcript entry the model never gets, plus its brief as a hidden message to the model
- Delivery that resolves once the stored session holds the message and rejects when the session ends first
- A short note in place of a repeated pool message

State:
- Messages not yet stored, in memory, checked every second

Facts:
- A user's interrupt clears Pi's queue and a dying Pi loses it; what a settled run did not take is given again, after an interrupt without starting a turn
- `/compact` interrupts a run without clearing the queue, so the copy left there is replaced by the short note
- Pi writes a new session's file only with its first user or assistant message, so an entry alone does not count as stored
- A running agent gets a message at its next step only if it asks for a turn
- The session manager is read once, since Pi's context throws once the session is replaced
- A message's key in the entry's details keeps it from being added twice, also in a resumed session

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](cards-tui.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)
- [`packages/agent-factory/src/pi/workspace-session.ts`](workspace-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`tellUser`](#interface-tellUser) | function | ×4 | ×5 | Shows `text` to the user, on stderr in a session without a UI. | `packages/agent-factory/src/pi/session-messages.ts:26-29` |
| [`SessionMessages`](#interface-SessionMessages) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pi/session-messages.ts:42-49` |
| [`addNotice`](#interface-addNotice) | function | ×1 | ×1 | Adds the whole notice as a transcript entry, which Pi never sends to the model, and hands the model its `brief`. | `packages/agent-factory/src/pi/session-messages.ts:37-40` |
| [`createSessionMessages`](#interface-createSessionMessages) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/session-messages.ts:53-102` |
| [`withoutRepeat`](#interface-withoutRepeat) | function | ×1 | ×1 | A short note in place of a message the session holds already; undefined for any other message. | `packages/agent-factory/src/pi/session-messages.ts:105-111` |

<a id="interface-tellUser"></a>

**`tellUser`** · `packages/agent-factory/src/pi/session-messages.ts:26-29` · function · ×4 files · ×5 uses

```ts
export function tellUser({ hasUI, ui }: Pick<ExtensionContext, "hasUI" | "ui">, text: string, level: "warning" | "error"): void
```

Shows `text` to the user, on stderr in a session without a UI.

<a id="interface-SessionMessages"></a>

**`SessionMessages`** · `packages/agent-factory/src/pi/session-messages.ts:42-49` · interface · ×1 files · ×1 uses

```ts
export interface SessionMessages
```

<a id="interface-addNotice"></a>

**`addNotice`** · `packages/agent-factory/src/pi/session-messages.ts:37-40` · function · ×1 files · ×1 uses

```ts
export function addNotice(pi: ExtensionAPI, brief: string, notice: ClaimedNotice, triggerTurn: boolean): void
```

Adds the whole notice as a transcript entry, which Pi never sends to the model, and hands the model its `brief`.

<a id="interface-createSessionMessages"></a>

**`createSessionMessages`** · `packages/agent-factory/src/pi/session-messages.ts:53-102` · function · ×1 files · ×1 uses

```ts
export function createSessionMessages(pi: ExtensionAPI, ctx: ExtensionContext): SessionMessages
```

<a id="interface-withoutRepeat"></a>

**`withoutRepeat`** · `packages/agent-factory/src/pi/session-messages.ts:105-111` · function · ×1 files · ×1 uses

```ts
export function withoutRepeat({ message }: MessageEndEvent, { sessionManager }: ExtensionContext)
```

A short note in place of a message the session holds already; undefined for any other message.
