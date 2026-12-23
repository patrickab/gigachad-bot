# `packages/completion-bridge/src/conformance/index.ts`

Entry `completion-bridge/conformance`: registers the `bun:test` suite every `Completer` must pass.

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
