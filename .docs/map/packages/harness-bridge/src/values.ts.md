# `packages/harness-bridge/src/values.ts`

Small shared helpers of harness-bridge: checking plain objects, lenient JSON parsing and paging through lists.

Used across the Pi engine and the place resolver, which both read data they cannot trust to be well formed. It also reads back who injected a context (a text for the agent that the user did not write) from its stored form.

Consumes:
- The contract's page, cursor, error and injection source types

Provides:
- Parsing and shape checks that answer `undefined` or false for bad data instead of throwing
- One paging rule for the session list and the transcript, rejecting a bad cursor or limit as `invalid_input`; search takes over the limit check and has no cursor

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

- [`packages/harness-bridge/src/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`packages/harness-bridge/src/pi/agentDir.ts`](pi/agentDir.ts.md)
- [`packages/harness-bridge/src/pi/catalogue.ts`](pi/catalogue.ts.md)
- [`packages/harness-bridge/src/pi/contextEdits.ts`](pi/contextEdits.ts.md)
- [`packages/harness-bridge/src/pi/definition.ts`](pi/definition.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](pi/ids.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](pi/service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](pi/service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/modelRequests.ts`](pi/service/modelRequests.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](pi/service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](pi/service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](pi/service/toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](pi/sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/structuredOutput.ts`](pi/structuredOutput.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](pi/transcriptItems.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](places/merge.ts.md)
- [`packages/harness-bridge/src/places/piExtras.ts`](places/piExtras.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](places/resolvePlace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isPlainObject`](#interface-isPlainObject) | function | ×14 | ×45 | Whether `value` is an object that is neither `null` nor an array. | `packages/harness-bridge/src/values.ts:9` |
| [`parsedJson`](#interface-parsedJson) | function | ×4 | ×7 | The JSON value of `text`; `undefined` when it is no JSON. | `packages/harness-bridge/src/values.ts:16-22` |
| [`pageOf`](#interface-pageOf) | function | ×3 | ×3 | One page of `items`: from the `cursor`'s offset (default 0), `limit` items (default all). | `packages/harness-bridge/src/values.ts:25-31` |
| [`sourceOf`](#interface-sourceOf) | function | ×2 | ×2 | The injection source a stored `value` names; `undefined` when it names none. | `packages/harness-bridge/src/values.ts:42-48` |
| [`validLimit`](#interface-validLimit) | function | ×1 | ×1 | `limit` when it is a positive integer or `undefined`; rejects any other with `invalid_input`. | `packages/harness-bridge/src/values.ts:34-39` |

<a id="interface-isPlainObject"></a>

**`isPlainObject`** · `packages/harness-bridge/src/values.ts:9` · function · ×14 files · ×45 uses

```ts
export function isPlainObject(value: Json | undefined): value is { [key: string]: Json }
```

Whether `value` is an object that is neither `null` nor an array.

<a id="interface-parsedJson"></a>

**`parsedJson`** · `packages/harness-bridge/src/values.ts:16-22` · function · ×4 files · ×7 uses

```ts
export function parsedJson(text: string): Json | undefined
```

The JSON value of `text`; `undefined` when it is no JSON.

<a id="interface-pageOf"></a>

**`pageOf`** · `packages/harness-bridge/src/values.ts:25-31` · function · ×3 files · ×3 uses

```ts
export function pageOf<T>(items: readonly T[], options: { cursor?: Cursor; limit?: number } = {}): Page<T>
```

One page of `items`: from the `cursor`'s offset (default 0), `limit` items (default all).

<a id="interface-sourceOf"></a>

**`sourceOf`** · `packages/harness-bridge/src/values.ts:42-48` · function · ×2 files · ×2 uses

```ts
export function sourceOf(value: unknown): InjectionSource | undefined
```

The injection source a stored `value` names; `undefined` when it names none.

<a id="interface-validLimit"></a>

**`validLimit`** · `packages/harness-bridge/src/values.ts:34-39` · function · ×1 files · ×1 uses

```ts
export function validLimit(limit: number | undefined): number | undefined
```

`limit` when it is a positive integer or `undefined`; rejects any other with `invalid_input`.
