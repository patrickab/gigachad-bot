# `src/frontend/lib/perf/interactions.ts`

Times user interactions from the input event to the paint of each of their steps.

Consumes:
- The sibling press, record, request timing and view modules

Provides:
- Starting, marking, ending and cancelling named interactions, one running per name
- A trace that marks the requests an interaction causes

Facts:
- A marked step is recorded only after the next animation frame and a timer task, so cancelling the interaction before that drops the step
- Ending an interaction, unlike cancelling it, still records the steps already marked and takes no further one
- An interaction has a time limit, checked when the running ones are read instead of by a timer

## Directory

- [`src/frontend/lib/perf/`](../perf.md)

## Imports

- [`src/frontend/lib/perf/presses.ts`](presses.ts.md)
- [`src/frontend/lib/perf/recording.ts`](recording.ts.md)
- [`src/frontend/lib/perf/records.ts`](records.ts.md)
- [`src/frontend/lib/perf/requestTimings.ts`](requestTimings.ts.md)
- [`src/frontend/lib/perf/view.ts`](view.ts.md)

## Imported by

- [`src/frontend/lib/perf/index.ts`](index.ts.md)
- [`src/frontend/lib/perf/requestHeaders.ts`](requestHeaders.ts.md)
- [`src/frontend/lib/perf/sending.ts`](sending.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cancelInteraction`](#interface-cancelInteraction) | function | ×34 | ×58 | Drop a running `name` with the steps marked but not painted yet, e.g. of a view closed before its content came. | `src/frontend/lib/perf/interactions.ts:168-170` |
| [`interactionPainted`](#interface-interactionPainted) | function | ×24 | ×40 | Record `step` of a running `name` after the next paint, once; call it from an effect that committed the step's content. | `src/frontend/lib/perf/interactions.ts:118-128` |
| [`startInteraction`](#interface-startInteraction) | function | ×21 | ×28 | Start `name` at the press being handled, else now, in place of a running one; `key` tells two targets apart. | `src/frontend/lib/perf/interactions.ts:95-104` |
| [`InteractionName`](#interface-InteractionName) | type | ×5 | ×4 |  | `src/frontend/lib/perf/interactions.ts:10-11` |
| [`handOutTrace`](#interface-handOutTrace) | function | ×3 | ×2 | Let the running `name` mark the requests from now on, in place of one started after it. | `src/frontend/lib/perf/interactions.ts:107-115` |
| [`PickerKind`](#interface-PickerKind) | type | ×2 | ×3 |  | `src/frontend/lib/perf/interactions.ts:8` |
| [`SearchKind`](#interface-SearchKind) | type | ×2 | ×1 |  | `src/frontend/lib/perf/interactions.ts:9` |
| [`endInteraction`](#interface-endInteraction) | function | ×2 | ×1 | End a running `name` that waits for no further step: those marked already are still recorded. | `src/frontend/lib/perf/interactions.ts:160-165` |
| [`Step`](#interface-Step) | type | ×1 | ×0 |  | `src/frontend/lib/perf/interactions.ts:12` |
| [`cancelAllInteractions`](#interface-cancelAllInteractions) | function | ×1 | ×1 | Drop all: a hidden page paints nothing. | `src/frontend/lib/perf/interactions.ts:173-175` |
| [`isInteractionRunning`](#interface-isInteractionRunning) | function | ×1 | ×1 |  | `src/frontend/lib/perf/interactions.ts:74-76` |
| [`startPageLoad`](#interface-startPageLoad) | function | ×1 | ×1 | Start `app_load`, which counts from the start of the navigation. | `src/frontend/lib/perf/interactions.ts:90-92` |
| [`tracingInteraction`](#interface-tracingInteraction) | function | ×1 | ×2 | The newest running interaction that marks requests with its trace, a `send` only until its message is painted and sent. | `src/frontend/lib/perf/interactions.ts:178-184` |

<a id="interface-cancelInteraction"></a>

**`cancelInteraction`** · `src/frontend/lib/perf/interactions.ts:168-170` · function · ×34 files · ×58 uses

```ts
export function cancelInteraction(name: InteractionName): void
```

Drop a running `name` with the steps marked but not painted yet, e.g. of a view closed before its content came.

<a id="interface-interactionPainted"></a>

**`interactionPainted`** · `src/frontend/lib/perf/interactions.ts:118-128` · function · ×24 files · ×40 uses

```ts
export function interactionPainted(name: InteractionName, step: Step, { key, count }: { key?: string; count?: number } = {}): void
```

Record `step` of a running `name` after the next paint, once; call it from an effect that committed the step's content.

<a id="interface-startInteraction"></a>

**`startInteraction`** · `src/frontend/lib/perf/interactions.ts:95-104` · function · ×21 files · ×28 uses

```ts
export function startInteraction(name: InteractionName, { key }: { key?: string } = {}): void
```

Start `name` at the press being handled, else now, in place of a running one; `key` tells two targets apart.

<a id="interface-InteractionName"></a>

**`InteractionName`** · `src/frontend/lib/perf/interactions.ts:10-11` · type · ×5 files · ×4 uses

```ts
export type InteractionName
```

<a id="interface-handOutTrace"></a>

**`handOutTrace`** · `src/frontend/lib/perf/interactions.ts:107-115` · function · ×3 files · ×2 uses

```ts
export function handOutTrace(name: InteractionName): void
```

Let the running `name` mark the requests from now on, in place of one started after it.

<a id="interface-PickerKind"></a>

**`PickerKind`** · `src/frontend/lib/perf/interactions.ts:8` · type · ×2 files · ×3 uses

```ts
export type PickerKind
```

<a id="interface-SearchKind"></a>

**`SearchKind`** · `src/frontend/lib/perf/interactions.ts:9` · type · ×2 files · ×1 uses

```ts
export type SearchKind
```

<a id="interface-endInteraction"></a>

**`endInteraction`** · `src/frontend/lib/perf/interactions.ts:160-165` · function · ×2 files · ×1 uses

```ts
export function endInteraction(name: InteractionName): void
```

End a running `name` that waits for no further step: those marked already are still recorded.

<a id="interface-Step"></a>

**`Step`** · `src/frontend/lib/perf/interactions.ts:12` · type · ×1 files · ×0 uses

```ts
export type Step
```

<a id="interface-cancelAllInteractions"></a>

**`cancelAllInteractions`** · `src/frontend/lib/perf/interactions.ts:173-175` · function · ×1 files · ×1 uses

```ts
export function cancelAllInteractions(): void
```

Drop all: a hidden page paints nothing.

<a id="interface-isInteractionRunning"></a>

**`isInteractionRunning`** · `src/frontend/lib/perf/interactions.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function isInteractionRunning(): boolean
```

<a id="interface-startPageLoad"></a>

**`startPageLoad`** · `src/frontend/lib/perf/interactions.ts:90-92` · function · ×1 files · ×1 uses

```ts
export function startPageLoad(): void
```

Start `app_load`, which counts from the start of the navigation.

<a id="interface-tracingInteraction"></a>

**`tracingInteraction`** · `src/frontend/lib/perf/interactions.ts:178-184` · function · ×1 files · ×2 uses

```ts
export function tracingInteraction(): Interaction | undefined
```

The newest running interaction that marks requests with its trace, a `send` only until its message is painted and sent.
