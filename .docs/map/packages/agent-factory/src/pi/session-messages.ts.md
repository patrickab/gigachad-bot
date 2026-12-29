# `packages/agent-factory/src/pi/session-messages.ts`

What the factory says in the user's Pi session: a word to the user (`tellUser`), a notice to user and model…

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
