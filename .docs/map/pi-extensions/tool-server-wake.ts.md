# `pi-extensions/tool-server-wake.ts`

Pi extension that brings terminal Pi what gigachad's tool server has for it: process news and other agents' messages.
Entry: Pi extension, installed as a user extension of terminal Pi

Terminal Pi calls the tool server over MCP. This extension follows the server's event stream for the session, so that a process exit or a message from another agent reaches the agent and starts a turn when it is idle. It tells the server that a message arrived only once Pi's session holds it.

Consumes:
- The tool server's event stream `/sessions/<id>/events` at development's tools address in deploy/addresses.json; `GIGACHAD_TOOLS_PORT` overrides the port
- The tool server's confirm route `/sessions/<id>/messages/<message id>/confirm` (contract `outside-session-messages`)
- `GIGACHAD_TOOLS_TOKEN`; without it the extension follows nothing

Provides:
- `GIGACHAD_TOOLS_SESSION` in Pi's environment, which the MCP configuration sends as session header
- Wake lines as follow-up messages that trigger a turn
- Messages of other agents, given between the steps of a running agent, or starting a turn of an idle one; people see the summary until they expand it

Invariants:
- The session variable must be set first in `session_start`, before Pi's MCP client resolves its headers
- It is installed as a link into this checkout, not as a copy: a copy does not find deploy/addresses.json
- A message is confirmed only when the session's entries hold its id and, for a session with a file, that file exists: Pi writes a new session's file only with its first user or assistant message
- The message id lies in the details of the session entry; without it a resumed session would get the message again

State:
- One open stream per session with its last event id, in memory; replaced at session start and ended at shutdown
- Per session, in memory: the messages not yet confirmed and those in Pi's queue

Facts:
- Pi reports no event when Esc clears its queue: a queued message the session does not hold when the run settles is given again, after an interrupt without starting a turn
- `/compact` interrupts a run but keeps Pi's queue, so the message is in the session and still queued; the `message_end` handler turns the later copy into a short note
- Entries are looked at every second because `message_end` handlers run before Pi appends the message; the same loop repeats a confirmation that failed, and status 404 ends it
- Pi loads a linked extension from its real location, so its relative import works through the link
- A dropped stream resumes from its last event after 2 seconds; status 410 reconnects without a cursor at once
- Status 401, on the stream or a confirmation, stops both for the session with a notice; other stream failures are retried silently

## Directory

- [`pi-extensions/`](../pi-extensions.md)

## Imports

- [`deploy/addresses.json`](../deploy/addresses.json.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SESSION_ENV`](#interface-SESSION_ENV) | constant | ×0 | ×0 |  | `pi-extensions/tool-server-wake.ts:30` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `pi-extensions/tool-server-wake.ts:57-114` |

<a id="interface-SESSION_ENV"></a>

**`SESSION_ENV`** · `pi-extensions/tool-server-wake.ts:30` · constant · ×0 files · ×0 uses

```ts
export const SESSION_ENV
```

<a id="interface-default"></a>

**`default`** · `pi-extensions/tool-server-wake.ts:57-114` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI)
```
