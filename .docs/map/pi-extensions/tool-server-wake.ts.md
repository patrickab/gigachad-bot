# `pi-extensions/tool-server-wake.ts`

Pi extension that wakes terminal Pi when gigachad's tool server reports something, such as a finished process.
Entry: Pi extension, installed as a user extension of terminal Pi

Terminal Pi calls the tool server over MCP. This extension follows the server's event stream for the session, so that a process exit or a message from another agent starts a new turn.

Consumes:
- The tool server's event stream `/sessions/<id>/events` at development's tools address in deploy/addresses.json; `GIGACHAD_TOOLS_PORT` overrides the port
- `GIGACHAD_TOOLS_TOKEN`; without it the extension follows nothing

Provides:
- `GIGACHAD_TOOLS_SESSION` in Pi's environment, which the MCP configuration sends as session header
- Wake lines as follow-up messages that trigger a turn; UI-only parts as transcript entries the model never sees

Invariants:
- The session variable must be set first in `session_start`, before Pi's MCP client resolves its headers
- It is installed as a link into this checkout, not as a copy: a copy does not find deploy/addresses.json

State:
- One open stream per session with its last event id, in memory; replaced at session start and ended at shutdown

Facts:
- Pi loads a linked extension from its real location, so its relative import works through the link
- A dropped stream resumes from its last event after 2 seconds; status 410 reconnects without a cursor at once
- Status 401 stops the stream for the session with a notice; every other failure is retried silently

## Directory

- [`pi-extensions/`](../pi-extensions.md)

## Imports

- [`deploy/addresses.json`](../deploy/addresses.json.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SESSION_ENV`](#interface-SESSION_ENV) | constant | ×0 | ×0 |  | `pi-extensions/tool-server-wake.ts:22` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `pi-extensions/tool-server-wake.ts:35-71` |

<a id="interface-SESSION_ENV"></a>

**`SESSION_ENV`** · `pi-extensions/tool-server-wake.ts:22` · constant · ×0 files · ×0 uses

```ts
export const SESSION_ENV
```

<a id="interface-default"></a>

**`default`** · `pi-extensions/tool-server-wake.ts:35-71` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI)
```
