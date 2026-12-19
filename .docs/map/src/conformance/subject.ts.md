# `src/conformance/subject.ts`

What a conformance suite is run against, and the per-suite engine connection every suite file shares. Suites use only…

## Directory

- [`src/conformance/`](../conformance.md)

## Imported by

- [`src/conformance/capabilities.ts`](capabilities.ts.md)
- [`src/conformance/checkpoints.ts`](checkpoints.ts.md)
- [`src/conformance/contextUsage.ts`](contextUsage.ts.md)
- [`src/conformance/events.ts`](events.ts.md)
- [`src/conformance/harnesses.ts`](harnesses.ts.md)
- [`src/conformance/index.ts`](index.ts.md)
- [`src/conformance/sessionListing.ts`](sessionListing.ts.md)
- [`src/conformance/transcript.ts`](transcript.ts.md)
- [`src/conformance/turnControl.ts`](turnControl.ts.md)
- [`src/conformance/turns.ts`](turns.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConformanceSubject`](#interface-ConformanceSubject) | type | ×10 | ×11 |  | `src/conformance/subject.ts:25-35` |
| [`useEngine`](#interface-useEngine) | function | ×9 | ×9 | Connects once before the enclosing `describe`'s tests and closes after them. Call inside a `describe`; read the engine… | `src/conformance/subject.ts:41-53` |
| [`CONNECT_TIMEOUT_MS`](#interface-CONNECT_TIMEOUT_MS) | constant | ×1 | ×1 | Suites start the engine themselves; allow a slow adapter to connect. | `src/conformance/subject.ts:7` |
| [`ConformanceScenarios`](#interface-ConformanceScenarios) | type | ×1 | ×0 | The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that… | `src/conformance/subject.ts:10-23` |

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `src/conformance/subject.ts:25-35` · type · ×10 files · ×11 uses

```ts
export type ConformanceSubject
```

<a id="interface-useEngine"></a>

**`useEngine`** · `src/conformance/subject.ts:41-53` · function · ×9 files · ×9 uses

```ts
export function useEngine(subject: ConformanceSubject): () => Engine
```

Connects once before the enclosing `describe`'s tests and closes after them.
Call inside a `describe`; read the engine from the returned getter inside tests.

<a id="interface-CONNECT_TIMEOUT_MS"></a>

**`CONNECT_TIMEOUT_MS`** · `src/conformance/subject.ts:7` · constant · ×1 files · ×1 uses

```ts
export const CONNECT_TIMEOUT_MS
```

Suites start the engine themselves; allow a slow adapter to connect.

<a id="interface-ConformanceScenarios"></a>

**`ConformanceScenarios`** · `src/conformance/subject.ts:10-23` · type · ×1 files · ×0 uses

```ts
export type ConformanceScenarios
```

The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that turn.
