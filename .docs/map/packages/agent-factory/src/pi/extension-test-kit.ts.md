# `packages/agent-factory/src/pi/extension-test-kit.ts`

Stand-in for Pi that loads the factory's Pi extension, so it can be sent events, tool calls and commands.

It provides the members of Pi's API and context that the extension calls, with answers that do nothing, so the extension can run without Pi. Tests replace the members they want to record or answer.

Consumes:
- The factory's extension (`pi/index.ts`) and Pi's types, which the type checker compares each member with

Provides:
- The extension loaded for one session: its registered tools, and ways to emit an event, call a tool or run a command

Invariants:
- It is free of the test runner and other kits, since `scripts/tool-sizes.ts` uses it too

Facts:
- A member the extension newly calls fails as "not a function" until it is added to the stand-in's API or context type
- It keeps one handler per event: a later registration replaces the earlier one
- It ends no session: a test that starts one emits `session_shutdown`

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)

## Imported by

- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SentMessage`](#interface-SentMessage) | type | ×0 | ×0 | A message the extension sends: always text. | `packages/agent-factory/src/pi/extension-test-kit.ts:16` |
| [`loadExtension`](#interface-loadExtension) | function | ×0 | ×0 | The factory's extension in a session of its own. | `packages/agent-factory/src/pi/extension-test-kit.ts:54-109` |

<a id="interface-SentMessage"></a>

**`SentMessage`** · `packages/agent-factory/src/pi/extension-test-kit.ts:16` · type · ×0 files · ×0 uses

```ts
export type SentMessage
```

A message the extension sends: always text.

<a id="interface-loadExtension"></a>

**`loadExtension`** · `packages/agent-factory/src/pi/extension-test-kit.ts:54-109` · function · ×0 files · ×0 uses

```ts
export function loadExtension({ cwd, sessionId, sessionFile, entries, api, context }: StandInSession)
```

The factory's extension in a session of its own.
