# `packages/agent-factory/src/pi/index.ts`

The agent factory's Pi extension: decides if a session works a task or supervises, and runs that kind's hooks
Entry: The agent factory's extension in a Pi session, for users and coders

The same extension serves two very different sessions: one in which an agent works on a factory task, and one in which a user directs the factory. This file tells them apart, registers every Pi event once and passes it to the right side. In a supervising session it keeps the factory's tools out of the model's sight until the user asks for the factory.

Consumes:
- Whether the process is a factory Pi, and whether the session branch holds a task
- The text of user messages, to notice a call of the factory or brainstorm skill

Provides:
- The `/factory` command, split by verb between the supervisor's and the task's session
- The `factory` tool and the card rendering for both kinds of session
- A mark that this process uses the release it loaded the extension from, which keeps promotions from deleting it

Invariants:
- Each Pi event is registered here once and reaches only the current kind; workspace hooks run only beside the supervisor
- A session that gets a task through `/factory start` stops being a supervisor: notices and widget end
- A release mark that cannot be written never stops a session from starting, and is shown at its start

State:
- In memory: the session's kind and whether a factory skill was called

Facts:
- The kind is decided again at every `session_start`, because Pi can switch sessions within one process
- A tool turns from hidden to visible by registering it again
- The skill call must be recognised both as typed and as the expanded `<skill name=...>` block, the form gigachad sends

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/base/release-users.ts`](../base/release-users.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](cards-tui.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/pi/workspace-session.ts`](workspace-session.ts.md)

## Imported by

- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/agent-factory/src/pi/index.ts:37-107` |

<a id="interface-default"></a>

**`default`** · `packages/agent-factory/src/pi/index.ts:37-107` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI)
```
