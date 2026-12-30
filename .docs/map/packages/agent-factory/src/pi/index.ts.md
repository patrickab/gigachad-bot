# `packages/agent-factory/src/pi/index.ts`

The agent factory's Pi extension: decides if a session works a task or supervises, and runs that kind's hooks
Entry: The agent factory's extension, loaded by Pi into a session

The same extension serves two very different sessions: one that works on a factory task, and one in which a user directs the factory. This file tells them apart, registers every Pi event once and passes it to the right side. In a supervising session it keeps the `factory` tool, `factory_message` and the supervisor's `map_read` out of the model's sight until the user asks for the factory; the `spawn_subagent` tool is visible from the start.

Consumes:
- Whether the session branch holds a task
- The text of user messages, to notice a call of the factory or brainstorm skill
- The release folder it was loaded from staying on disk: the parts imported later come from it, also after a promotion

Provides:
- The `/factory` command, split by verb between the supervisor's and the task's session
- The `factory` tool and the card rendering for both kinds of session
- The supervisor part, built at load for every session, which registers `spawn_subagent`
- A mark that this process uses the release it loaded the extension from, which keeps promotions from deleting it

Invariants:
- Each Pi event is registered here once and goes to the current kind's handler; a task part that is loaded also gets `session_start` in a supervisor session
- Workspace hooks run beside the supervisor only, except the one at shutdown
- A session that gets a task through `/factory start` stops being a supervisor for good
- A release mark that cannot be written never stops a session from starting, and is shown at its start

State:
- In memory: the task part once loaded, whether the session holds a task, and whether the hidden tools were offered

Facts:
- The shutdown of a supervisor session is awaited, so its notifier can give back claimed notices before Pi exits; that wait is bounded in the notifier
- The kind is decided again at every `session_start`, because Pi can switch sessions within one process
- A tool turns from hidden to visible by registering it again
- The skill call must be recognised both as typed and as the expanded `<skill name=...>` block, the form gigachad sends
- After the skill call the tools stay visible for the rest of the session
- `message_end` is handled for both kinds of session: it replaces a pool message the session holds already with a short note
- The task session is imported only for a session with a task, a `/factory` task verb or a scout started by the session, and the real `map_read` with the skill call: a static import of either makes every session of the user load most of the factory at its start
- The skill call's `input` handler resolves only once the tools are registered, so the turn it starts has them; when that fails, the next skill call tries again
- Pi loads the extension by its real path, so a relative import made later reaches the same release and the same module instances

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/spawn-subagent-tool.ts`](../actions/spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/base/release-users.ts`](../base/release-users.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](cards-tui.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/pi/pool-tool.ts`](pool-tool.ts.md)
- [`packages/agent-factory/src/pi/register-factory-tool.ts`](register-factory-tool.ts.md)
- [`packages/agent-factory/src/pi/session-messages.ts`](session-messages.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)
- [`packages/agent-factory/src/pi/workspace-session.ts`](workspace-session.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/extension-test-kit.ts`](extension-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/index.ts:34-132` |

<a id="interface-default"></a>

**`default`** · `packages/agent-factory/src/pi/index.ts:34-132` · function · ×1 files · ×1 uses

```ts
export default function (pi: ExtensionAPI)
```
