# `packages/harness-bridge/src/pi/service/injectedContext.ts`

Puts information from outside, such as a finished background process, into a running or idle session.

The agent then sees the information as context instead of as a user message. An injection goes into the running turn, starts a turn of its own when it asks for a reaction, or is quietly added to an idle conversation. Most of the module makes sure that an injection racing the end or the interrupt of a turn is neither lost nor given twice.

Consumes:
- The engine extension's inject command inside Pi, which stores the injection as a custom message
- Pi's run start and message end events, which show when a steered injection can be sent and when it was read
- Turn control's mark on a turn being interrupted, and its signal right before an interrupt empties Pi's queue

Provides:
- Delivery of a validated injection, answering whether it went into a running turn, started one or was added idle
- A second delivery of what a run left unread when its turn ended
- Word to turn control that Pi holds an unread injection, during which the user's steers stay held
- For an injection with a key: an answer only once the session file holds it, and nothing added when the file already does

Invariants:
- An injection is steered only after Pi's run of that turn began; earlier it would land before the turn's user message
- Nothing is steered into a turn once its interrupt was requested
- A steered injection counts as unread until Pi's message end carries the same details
- An injection an interrupt overtook is kept in the conversation and never starts a turn, whatever it asked for
- A redelivered injection keeps its stored details, so its transcript item keeps its turn
- A redelivery moves to the next unread injection once the current one is handed over (steered or its turn start recorded), not once read, so an interrupt still finds the later ones
- A keyed call rejects only when its injection is under way no more, since a repeated call starts anew
- The keys the session file holds are read on every branch, and again right before each write, in case a Pi of a killed service wrote meanwhile

State:
- Unread injections, begun runs and waiters per session, and the keyed calls under way, in memory; a service restart forgets unread injections, and a repeated keyed call gives its injection again

Facts:
- Pi can be idle again before the service took its settled event: a `running` delivery arriving then stays unread and is delivered when the turn ends
- The running turn is read on arrival, before any await: the reads before delivery can outlast a whole interrupt
- Injections with equal details are interchangeable when matching what Pi read
- After a turn that ended without an interrupt, Pi's queue may still hold an unread injection: a turn already running again reads it, else the queue is emptied before redelivery
- An idle append is refused while a Pi outside the service holds the session, as a turn start is
- The summary must be one line; empty text, summary or key is rejected
- A redelivery that fails is logged to stderr, and rejects the call when it has a key; the others of the same turn are still tried, unless emptying Pi's queue failed
- A keyed injection that opened a turn which ended without storing it, not interrupted, rejects unavailable instead of starting another turn
- A keyed call into a running turn answers where the injection ended up, which differs from that turn when the turn ended before reading it
- Pi holds an idle append back while a run it started by itself goes on, so a keyed one asks the file until Pi streams no more
- An idle append is polled for in the file rather than awaited by event: a failed append gives no event, so waiting for the event alone could hang
- Known limit, untested: an injection arriving just as a turn ends, while a queued follow-up starts at once, is delivered only after the follow-up's turn; steers stay held until then

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piExtension.ts`](../piExtension.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/injectedContext.ts:63` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/injectedContext.ts:63` · unknown · ×1 files · ×1 uses
