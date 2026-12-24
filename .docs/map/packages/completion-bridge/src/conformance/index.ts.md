# `packages/completion-bridge/src/conformance/index.ts`

Shared test suite that every chat-completion adapter must pass, run against a scripted fake provider.
Entry: Package entry `completion-bridge/conformance`: the suite an adapter's tests run

It keeps the adapters interchangeable: each adapter's own tests call it with a stub of its provider. It covers text, streaming, usage, tool calls, images, reasoning, refusals, broken streams and cancelling.

Consumes:
- A conformance subject: the adapter over a stubbed provider that plays scripted steps and records the calls it received

Provides:
- The registration of the `bun:test` suite for one adapter

Invariants:
- Only what holds for every adapter is tested here; behaviour of a single adapter belongs in that adapter's own tests
- Every test starts and closes its own subject and waits on what the provider or the stream does, polling for the provider's first call, never on a fixed time

Facts:
- Text may arrive in any number of chunks with other chunks between, so tests compare joined text
- The suite expects a refusal to reject with the provider's status for streams too, which the real OMP gateway does not do: it answers 200 before it asks the provider (README)
- The refusal test passes for OMP because its stub answers a refused stream with the HTTP status itself, unlike the real gateway
- No step scripts an answer cut by the token limit or a stream that ends without a finish reason

## Directory

- [`packages/completion-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/completion-bridge/src/conformance/subject.ts`](subject.ts.md)
- [`packages/completion-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConformanceSubject`](subject.ts.md#interface-ConformanceSubject) | re-export | ×0 | ×0 | from packages/completion-bridge/src/conformance/subject.ts | `packages/completion-bridge/src/conformance/index.ts:19` |
| [`ProviderCall`](subject.ts.md#interface-ProviderCall) | re-export | ×0 | ×0 | from packages/completion-bridge/src/conformance/subject.ts | `packages/completion-bridge/src/conformance/index.ts:19` |
| [`ProviderStep`](subject.ts.md#interface-ProviderStep) | re-export | ×0 | ×0 | from packages/completion-bridge/src/conformance/subject.ts | `packages/completion-bridge/src/conformance/index.ts:19` |
| [`RunningSubject`](subject.ts.md#interface-RunningSubject) | re-export | ×0 | ×0 | from packages/completion-bridge/src/conformance/subject.ts | `packages/completion-bridge/src/conformance/index.ts:19` |
| [`runConformance`](#interface-runConformance) | function | ×0 | ×0 | Register the suite for one adapter. | `packages/completion-bridge/src/conformance/index.ts:109-266` |

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `packages/completion-bridge/src/conformance/index.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`packages/completion-bridge/src/conformance/subject.ts`](subject.ts.md#interface-ConformanceSubject)

<a id="interface-ProviderCall"></a>

**`ProviderCall`** · `packages/completion-bridge/src/conformance/index.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`packages/completion-bridge/src/conformance/subject.ts`](subject.ts.md#interface-ProviderCall)

<a id="interface-ProviderStep"></a>

**`ProviderStep`** · `packages/completion-bridge/src/conformance/index.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`packages/completion-bridge/src/conformance/subject.ts`](subject.ts.md#interface-ProviderStep)

<a id="interface-RunningSubject"></a>

**`RunningSubject`** · `packages/completion-bridge/src/conformance/index.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`packages/completion-bridge/src/conformance/subject.ts`](subject.ts.md#interface-RunningSubject)

<a id="interface-runConformance"></a>

**`runConformance`** · `packages/completion-bridge/src/conformance/index.ts:109-266` · function · ×0 files · ×0 uses

```ts
export function runConformance(subject: ConformanceSubject): void
```

Register the suite for one adapter.
