# `packages/agent-factory/src/pi/extension-test-kit.ts`

The stand-in for Pi that the factory's extension (`index.ts`) is loaded into: the members of Pi's API and context the…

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
