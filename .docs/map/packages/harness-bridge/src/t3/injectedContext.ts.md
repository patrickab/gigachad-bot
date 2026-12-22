# `packages/harness-bridge/src/t3/injectedContext.ts`

injectContext on the t3 fork: wraps an injection as a fork message and steers or starts a turn with it.

The injection travels as an <injected_context> block (one JSON header line, then the text) so any connection can read it back later and map it to a context_injected item.

Consumes:
- turnControl.ts steering and turn start
- threadRuns.ts and mapping.ts run states

Provides:
- injectContext, injectedMessageText, injectedContextOf, CAPABILITIES

Invariants:
- Never declares idleContext
- A user message whose text is exactly such a block reads as an injection

Facts:
- requireValidInjection, sourceOf, OUTCOMES and the error texts duplicate validInjection/sourceOf in pi/service/injectedContext.ts
- parsedJson is also defined in pi/ids.ts, t3/mapping.ts and t3/sessionListing.ts

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`packages/harness-bridge/src/t3/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`injectedContextOf`](#interface-injectedContextOf) | function | ×2 | ×2 | The injection a fork message text carries; `undefined` for a text `injectedMessageText` did not write. | `packages/harness-bridge/src/t3/injectedContext.ts:135-147` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/injectedContext.ts:49` |
| [`injectContext`](#interface-injectContext) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/injectedContext.ts:58-68` |
| [`injectedMessageText`](#interface-injectedMessageText) | function | ×0 | ×0 | The fork message text an injection travels as; holds `input.text` verbatim. | `packages/harness-bridge/src/t3/injectedContext.ts:129-132` |

<a id="interface-injectedContextOf"></a>

**`injectedContextOf`** · `packages/harness-bridge/src/t3/injectedContext.ts:135-147` · function · ×2 files · ×2 uses

```ts
export function injectedContextOf(messageText: string): InjectedContext | undefined
```

The injection a fork message text carries; `undefined` for a text `injectedMessageText` did not write.

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/injectedContext.ts:49` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-injectContext"></a>

**`injectContext`** · `packages/harness-bridge/src/t3/injectedContext.ts:58-68` · function · ×0 files · ×0 uses

```ts
export async function injectContext(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  input: InjectedContext,
): Promise<InjectResult>
```

<a id="interface-injectedMessageText"></a>

**`injectedMessageText`** · `packages/harness-bridge/src/t3/injectedContext.ts:129-132` · function · ×0 files · ×0 uses

```ts
export function injectedMessageText(input: InjectedContext): string
```

The fork message text an injection travels as; holds `input.text` verbatim.
