# `src/frontend/lib/perf/requestHeaders.ts`

The two headers that mark every request of the data layer for the performance records. Never import the data layer…

## Directory

- [`src/frontend/lib/perf/`](../perf.md)

## Imports

- [`src/frontend/lib/paths.ts`](../paths.ts.md)
- [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md)
- [`src/frontend/lib/perf/presses.ts`](presses.ts.md)
- [`src/frontend/lib/perf/recording.ts`](recording.ts.md)
- [`src/frontend/lib/perf/requestTimings.ts`](requestTimings.ts.md)
- [`src/frontend/lib/perf/view.ts`](view.ts.md)

## Imported by

- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/lib/clientSetup.ts`](../clientSetup.ts.md)
- [`src/frontend/lib/perf/sending.ts`](sending.ts.md)
- [`src/frontend/lib/perf/streamMessages.ts`](streamMessages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isUnwatched`](#interface-isUnwatched) | constant | ×2 | ×2 | A preview or a browser an agent drives. | `src/frontend/lib/perf/requestHeaders.ts:15` |
| [`Cause`](#interface-Cause) | type | ×1 | ×1 |  | `src/frontend/lib/perf/requestHeaders.ts:10` |
| [`currentCause`](#interface-currentCause) | function | ×1 | ×1 | Whether what the page does now counts as caused by the user: an interaction runs or a press was just now. | `src/frontend/lib/perf/requestHeaders.ts:18-20` |
| [`isAgentBrowser`](#interface-isAgentBrowser) | constant | ×1 | ×1 |  | `src/frontend/lib/perf/requestHeaders.ts:12` |
| [`requestHeaders`](#interface-requestHeaders) | function | ×1 | ×1 | The headers of a request that starts now, with the trace of the newest running interaction or a fresh one; none while… | `src/frontend/lib/perf/requestHeaders.ts:23-37` |

<a id="interface-isUnwatched"></a>

**`isUnwatched`** · `src/frontend/lib/perf/requestHeaders.ts:15` · constant · ×2 files · ×2 uses

```ts
export const isUnwatched
```

A preview or a browser an agent drives.

<a id="interface-Cause"></a>

**`Cause`** · `src/frontend/lib/perf/requestHeaders.ts:10` · type · ×1 files · ×1 uses

```ts
export type Cause
```

<a id="interface-currentCause"></a>

**`currentCause`** · `src/frontend/lib/perf/requestHeaders.ts:18-20` · function · ×1 files · ×1 uses

```ts
export function currentCause(): Cause
```

Whether what the page does now counts as caused by the user: an interaction runs or a press was just now.

<a id="interface-isAgentBrowser"></a>

**`isAgentBrowser`** · `src/frontend/lib/perf/requestHeaders.ts:12` · constant · ×1 files · ×1 uses

```ts
export const isAgentBrowser
```

<a id="interface-requestHeaders"></a>

**`requestHeaders`** · `src/frontend/lib/perf/requestHeaders.ts:23-37` · function · ×1 files · ×1 uses

```ts
export function requestHeaders(): Record<string, string>
```

The headers of a request that starts now, with the trace of the newest running interaction or a fresh one; none while recording is off.
