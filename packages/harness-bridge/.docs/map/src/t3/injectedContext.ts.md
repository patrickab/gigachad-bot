# `src/t3/injectedContext.ts`

Injecting context for a t3 session's agent (`injectContext`): declares `injectContext`, never `idleContext`.

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`injectedContextOf`](#interface-injectedContextOf) | function | ×2 | ×2 | The injection a fork message text carries; `undefined` for a text `injectedMessageText` did not write. | `src/t3/injectedContext.ts:135-147` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/injectedContext.ts:49` |
| [`injectContext`](#interface-injectContext) | function | ×0 | ×0 |  | `src/t3/injectedContext.ts:58-68` |
| [`injectedMessageText`](#interface-injectedMessageText) | function | ×0 | ×0 | The fork message text an injection travels as; holds `input.text` verbatim. | `src/t3/injectedContext.ts:129-132` |

<a id="interface-injectedContextOf"></a>

**`injectedContextOf`** · `src/t3/injectedContext.ts:135-147` · function · ×2 files · ×2 uses

```ts
export function injectedContextOf(messageText: string): InjectedContext | undefined
```

The injection a fork message text carries; `undefined` for a text `injectedMessageText` did not write.

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/injectedContext.ts:49` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-injectContext"></a>

**`injectContext`** · `src/t3/injectedContext.ts:58-68` · function · ×0 files · ×0 uses

```ts
export async function injectContext(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  input: InjectedContext,
): Promise<InjectResult>
```

<a id="interface-injectedMessageText"></a>

**`injectedMessageText`** · `src/t3/injectedContext.ts:129-132` · function · ×0 files · ×0 uses

```ts
export function injectedMessageText(input: InjectedContext): string
```

The fork message text an injection travels as; holds `input.text` verbatim.
