# `packages/harness-bridge/src/values.ts`

Small shared helpers of harness-bridge: checking values, lenient JSON parsing, error texts and paging through lists.

Shared by the code that reads data it cannot trust to be well formed, such as place and agent files, connector definitions and stored session entries. It also reads back who injected a context (a text for the agent that the user did not write) from its stored form.

Consumes:
- The contract's page, cursor, error and injection source types

Provides:
- Parsing and shape checks that answer `undefined` or false for bad data instead of throwing
- One meaning of a filled string: a string with more than whitespace
- One wording of a caught error's message, whether or not it is an `Error`
- One paging rule for the session list, the transcript and a session's model requests, rejecting a bad cursor or limit as `invalid_input`; search takes over the limit check

Invariants:
- It is internal: no package entry exports it
- A page limit is a positive integer or absent; 0 is refused

Facts:
- A page cursor is the plain position of the next item, so a list that changes between two calls can repeat or skip items
- Failed JSON parsing answers `undefined`, while the valid JSON text `null` answers `null`: callers have to tell them apart
- A cursor past the end gives an empty last page, not an error

## Directory

- [`packages/harness-bridge/src/`](../src.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](contract.ts.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../agent-factory/scripts/measure-looks.ts.md)
- [`packages/harness-bridge/src/agents/layerKinds.ts`](agents/layerKinds.ts.md)
- [`packages/harness-bridge/src/connectors/connector.ts`](connectors/connector.ts.md)
- [`packages/harness-bridge/src/connectors/connectorKinds.ts`](connectors/connectorKinds.ts.md)
- [`packages/harness-bridge/src/library/claudeAgentFile.ts`](library/claudeAgentFile.ts.md)
- [`packages/harness-bridge/src/library/claudeBundle.ts`](library/claudeBundle.ts.md)
- [`packages/harness-bridge/src/library/claudeMcpServers.ts`](library/claudeMcpServers.ts.md)
- [`packages/harness-bridge/src/library/library.ts`](library/library.ts.md)
- [`packages/harness-bridge/src/library/storage.ts`](library/storage.ts.md)
- [`packages/harness-bridge/src/messagePools/tool.ts`](messagePools/tool.ts.md)
- [`packages/harness-bridge/src/pi/agentDir.ts`](pi/agentDir.ts.md)
- [`packages/harness-bridge/src/pi/catalogue.ts`](pi/catalogue.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](pi/client.ts.md)
- [`packages/harness-bridge/src/pi/connectorLogins.ts`](pi/connectorLogins.ts.md)
- [`packages/harness-bridge/src/pi/contextBreakdown.ts`](pi/contextBreakdown.ts.md)
- [`packages/harness-bridge/src/pi/contextEdits.ts`](pi/contextEdits.ts.md)
- [`packages/harness-bridge/src/pi/definition.ts`](pi/definition.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](pi/ids.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](pi/launch.ts.md)
- [`packages/harness-bridge/src/pi/mcpAuthFile.ts`](pi/mcpAuthFile.ts.md)
- [`packages/harness-bridge/src/pi/service/btw.ts`](pi/service/btw.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](pi/service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/connectorRelay.ts`](pi/service/connectorRelay.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](pi/service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](pi/service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/modelRequests.ts`](pi/service/modelRequests.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](pi/service/models.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](pi/service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sendOnce.ts`](pi/service/sendOnce.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](pi/service/server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](pi/service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](pi/service/toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](pi/service/turnControl.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](pi/sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/structuredOutput.ts`](pi/structuredOutput.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](pi/transcriptItems.ts.md)
- [`packages/harness-bridge/src/places/frontmatter.ts`](places/frontmatter.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](places/merge.ts.md)
- [`packages/harness-bridge/src/places/piExtras.ts`](places/piExtras.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](places/resolvePlace.ts.md)
- [`packages/harness-bridge/src/subagents/index.ts`](subagents/index.ts.md)
- [`packages/harness-bridge/src/tools/mcp.ts`](tools/mcp.ts.md)
- [`packages/harness-bridge/src/tools/tokenStore.ts`](tools/tokenStore.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isPlainObject`](#interface-isPlainObject) | function | ×26 | ×70 | Whether `value` is an object that is neither `null` nor an array. | `packages/harness-bridge/src/values.ts:5` |
| [`errorText`](#interface-errorText) | function | ×14 | ×26 | The message of a caught `error`; its string form when it is no `Error`. | `packages/harness-bridge/src/values.ts:27-29` |
| [`parsedJson`](#interface-parsedJson) | function | ×9 | ×14 | The JSON value of `text`; `undefined` when it is no JSON. | `packages/harness-bridge/src/values.ts:32-38` |
| [`isFilledString`](#interface-isFilledString) | function | ×6 | ×23 | Whether `value` is a string with more than whitespace. | `packages/harness-bridge/src/values.ts:12-14` |
| [`isStringList`](#interface-isStringList) | function | ×6 | ×25 |  | `packages/harness-bridge/src/values.ts:16-18` |
| [`pageOf`](#interface-pageOf) | function | ×3 | ×5 | One page of `items`, all by default. A `cursor` it did not make and a `limit` below 1 reject `invalid_input`. | `packages/harness-bridge/src/values.ts:41-47` |
| [`isNamedReference`](#interface-isNamedReference) | function | ×2 | ×2 | Whether `value` names something, optionally in one version. | `packages/harness-bridge/src/values.ts:21-24` |
| [`sourceOf`](#interface-sourceOf) | function | ×2 | ×2 | The injection source a stored `value` names; `undefined` when it names none. | `packages/harness-bridge/src/values.ts:58-64` |
| [`validLimit`](#interface-validLimit) | function | ×1 | ×1 | `limit` itself; rejects `invalid_input` when it is given and no positive integer. | `packages/harness-bridge/src/values.ts:50-55` |

<a id="interface-isPlainObject"></a>

**`isPlainObject`** · `packages/harness-bridge/src/values.ts:5` · function · ×26 files · ×70 uses

```ts
export function isPlainObject(value: Json | undefined): value is { [key: string]: Json }
```

Whether `value` is an object that is neither `null` nor an array.

<a id="interface-errorText"></a>

**`errorText`** · `packages/harness-bridge/src/values.ts:27-29` · function · ×14 files · ×26 uses

```ts
export function errorText(error: unknown): string
```

The message of a caught `error`; its string form when it is no `Error`.

<a id="interface-parsedJson"></a>

**`parsedJson`** · `packages/harness-bridge/src/values.ts:32-38` · function · ×9 files · ×14 uses

```ts
export function parsedJson(text: string): Json | undefined
```

The JSON value of `text`; `undefined` when it is no JSON.

<a id="interface-isFilledString"></a>

**`isFilledString`** · `packages/harness-bridge/src/values.ts:12-14` · function · ×6 files · ×23 uses

```ts
export function isFilledString(value: unknown): value is string
```

Whether `value` is a string with more than whitespace.

<a id="interface-isStringList"></a>

**`isStringList`** · `packages/harness-bridge/src/values.ts:16-18` · function · ×6 files · ×25 uses

```ts
export function isStringList(value: unknown): value is string[]
```

<a id="interface-pageOf"></a>

**`pageOf`** · `packages/harness-bridge/src/values.ts:41-47` · function · ×3 files · ×5 uses

```ts
export function pageOf<T>(items: readonly T[], options: { cursor?: Cursor; limit?: number } = {}): Page<T>
```

One page of `items`, all by default. A `cursor` it did not make and a `limit` below 1 reject `invalid_input`.

<a id="interface-isNamedReference"></a>

**`isNamedReference`** · `packages/harness-bridge/src/values.ts:21-24` · function · ×2 files · ×2 uses

```ts
export function isNamedReference(value: unknown): value is { name: string; version?: string }
```

Whether `value` names something, optionally in one version.

<a id="interface-sourceOf"></a>

**`sourceOf`** · `packages/harness-bridge/src/values.ts:58-64` · function · ×2 files · ×2 uses

```ts
export function sourceOf(value: unknown): InjectionSource | undefined
```

The injection source a stored `value` names; `undefined` when it names none.

<a id="interface-validLimit"></a>

**`validLimit`** · `packages/harness-bridge/src/values.ts:50-55` · function · ×1 files · ×1 uses

```ts
export function validLimit(limit: number | undefined): number | undefined
```

`limit` itself; rejects `invalid_input` when it is given and no positive integer.
