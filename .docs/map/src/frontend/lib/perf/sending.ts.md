# `src/frontend/lib/perf/sending.ts`

Sends the buffered records to the backend: now and then while the page is idle, and at once when it gets hidden. A…

## Directory

- [`src/frontend/lib/perf/`](../perf.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../client/index.ts.md)
- [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md)
- [`src/frontend/lib/perf/records.ts`](records.ts.md)
- [`src/frontend/lib/perf/requestHeaders.ts`](requestHeaders.ts.md)

## Imported by

- [`src/frontend/lib/perf/index.ts`](index.ts.md)
- [`src/frontend/lib/perf/smoothness.ts`](smoothness.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startSending`](#interface-startSending) | function | ×1 | ×1 |  | `src/frontend/lib/perf/sending.ts:15-22` |
| [`whenIdle`](#interface-whenIdle) | function | ×1 | ×1 | Run `callback` once the page is idle, or at once where the browser cannot tell. | `src/frontend/lib/perf/sending.ts:31-35` |

<a id="interface-startSending"></a>

**`startSending`** · `src/frontend/lib/perf/sending.ts:15-22` · function · ×1 files · ×1 uses

```ts
export function startSending(): void
```

<a id="interface-whenIdle"></a>

**`whenIdle`** · `src/frontend/lib/perf/sending.ts:31-35` · function · ×1 files · ×1 uses

```ts
export function whenIdle(callback: () => void): void
```

Run `callback` once the page is idle, or at once where the browser cannot tell.
