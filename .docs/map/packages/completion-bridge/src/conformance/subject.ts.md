# `packages/completion-bridge/src/conformance/subject.ts`

What the conformance suite runs against: an adapter over a stubbed provider that the suite scripts and observes.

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
