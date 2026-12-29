# `src/frontend/lib/perf/sending.ts`

Sends the buffered performance records to the backend, when the page is idle and when it is hidden or closed.

Consumes:
- The record buffer and the data layer's call that posts page records
- Running interactions: sending is put off while one runs, so that it does not slow what is measured

Provides:
- Sending about 30 seconds after a record arrives, once idle
- Sending at once when the page is hidden or closed, after cancelling all running interactions
- Running a callback when the browser is idle, or at once where it cannot tell (Safari)

Invariants:
- A failed sending is dropped without retry and never disturbs the page

Facts:
- Only the first batch at page end is kept alive, limited to 60 KiB because the browser keeps at most 64 KiB alive; further batches arrive only if the page lives on
- A batch holds at most 200 records
- The size limit counts characters as bytes, which holds only while record texts are ASCII
- `pagehide` is listened for because Safari closes a page without a visibility change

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
