# `packages/completion-bridge/src/conformance/subject.ts`

Defines the fake-provider setup an adapter must supply to run the shared adapter test suite.

It is the seam between the suite and each adapter's stub in the package's test folders: the suite scripts what the provider does next and inspects what reached it. It holds types only.

Provides:
- The provider steps the suite can script (answer, refuse, break, hang) and the record of each call received

Invariants:
- A stub fails the way the real provider does, so that the adapter's own error mapping is tested; OMP's stub departs from it for a refused stream, which it answers with the HTTP status while the real gateway answers 200 first
- A subject reaches loopback at most: no `omp` binary, model, login or network
- The subject's model is an `anthropic/<id>` one that reasons at least up to level `high`, takes images and calls tools

## Directory

- [`packages/completion-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/completion-bridge/src/index.ts`](../index.ts.md)

## Imported by

- [`packages/completion-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConformanceSubject`](#interface-ConformanceSubject) | type | ×1 | ×1 |  | `packages/completion-bridge/src/conformance/subject.ts:43` |
| [`ProviderCall`](#interface-ProviderCall) | type | ×1 | ×1 | One completion call as the provider received it, behind the adapter. | `packages/completion-bridge/src/conformance/subject.ts:19-29` |
| [`ProviderStep`](#interface-ProviderStep) | type | ×1 | ×2 | What the stubbed provider does with the next completion call. | `packages/completion-bridge/src/conformance/subject.ts:8-16` |
| [`RunningSubject`](#interface-RunningSubject) | type | ×1 | ×5 |  | `packages/completion-bridge/src/conformance/subject.ts:31-41` |

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `packages/completion-bridge/src/conformance/subject.ts:43` · type · ×1 files · ×1 uses

```ts
export type ConformanceSubject
```

<a id="interface-ProviderCall"></a>

**`ProviderCall`** · `packages/completion-bridge/src/conformance/subject.ts:19-29` · type · ×1 files · ×1 uses

```ts
export type ProviderCall
```

One completion call as the provider received it, behind the adapter.

<a id="interface-ProviderStep"></a>

**`ProviderStep`** · `packages/completion-bridge/src/conformance/subject.ts:8-16` · type · ×1 files · ×2 uses

```ts
export type ProviderStep
```

What the stubbed provider does with the next completion call.

<a id="interface-RunningSubject"></a>

**`RunningSubject`** · `packages/completion-bridge/src/conformance/subject.ts:31-41` · type · ×1 files · ×5 uses

```ts
export type RunningSubject
```
