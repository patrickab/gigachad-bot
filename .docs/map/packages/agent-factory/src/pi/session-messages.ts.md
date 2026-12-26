# `packages/agent-factory/src/pi/session-messages.ts`

Adds pool messages to the user's Pi session and tells when each one is safe there: once the stored session holds it.

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](cards-tui.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionMessages`](#interface-SessionMessages) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pi/session-messages.ts:24-31` |
| [`createSessionMessages`](#interface-createSessionMessages) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/session-messages.ts:35-88` |
| [`withoutRepeat`](#interface-withoutRepeat) | function | ×1 | ×1 | A short note in place of a message the session holds already; undefined for any other message. | `packages/agent-factory/src/pi/session-messages.ts:91-97` |

<a id="interface-SessionMessages"></a>

**`SessionMessages`** · `packages/agent-factory/src/pi/session-messages.ts:24-31` · interface · ×1 files · ×1 uses

```ts
export interface SessionMessages
```

<a id="interface-createSessionMessages"></a>

**`createSessionMessages`** · `packages/agent-factory/src/pi/session-messages.ts:35-88` · function · ×1 files · ×1 uses

```ts
export function createSessionMessages(pi: ExtensionAPI, ctx: ExtensionContext): SessionMessages
```

<a id="interface-withoutRepeat"></a>

**`withoutRepeat`** · `packages/agent-factory/src/pi/session-messages.ts:91-97` · function · ×1 files · ×1 uses

```ts
export function withoutRepeat({ message }: MessageEndEvent, { sessionManager }: ExtensionContext)
```

A short note in place of a message the session holds already; undefined for any other message.
