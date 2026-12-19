# `src/conformance/index.ts`

Entry `harness-bridge/conformance`: registers the `bun:test` suites an engine adapter must pass to be compatible. Each…

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/capabilities.ts`](capabilities.ts.md)
- [`src/conformance/checkpoints.ts`](checkpoints.ts.md)
- [`src/conformance/contextUsage.ts`](contextUsage.ts.md)
- [`src/conformance/events.ts`](events.ts.md)
- [`src/conformance/harnesses.ts`](harnesses.ts.md)
- [`src/conformance/sessionListing.ts`](sessionListing.ts.md)
- [`src/conformance/subject.ts`](subject.ts.md)
- [`src/conformance/transcript.ts`](transcript.ts.md)
- [`src/conformance/turnControl.ts`](turnControl.ts.md)
- [`src/conformance/turns.ts`](turns.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConformanceScenarios`](subject.ts.md#interface-ConformanceScenarios) | re-export | ×0 | ×0 | from src/conformance/subject.ts | `src/conformance/index.ts:15` |
| [`ConformanceSubject`](subject.ts.md#interface-ConformanceSubject) | re-export | ×0 | ×0 | from src/conformance/subject.ts | `src/conformance/index.ts:15` |
| [`runConformance`](#interface-runConformance) | function | ×0 | ×0 |  | `src/conformance/index.ts:17-27` |

<a id="interface-ConformanceScenarios"></a>

**`ConformanceScenarios`** · `src/conformance/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`src/conformance/subject.ts`](subject.ts.md#interface-ConformanceScenarios)

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `src/conformance/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`src/conformance/subject.ts`](subject.ts.md#interface-ConformanceSubject)

<a id="interface-runConformance"></a>

**`runConformance`** · `src/conformance/index.ts:17-27` · function · ×0 files · ×0 uses

```ts
export function runConformance(subject: ConformanceSubject): void
```
