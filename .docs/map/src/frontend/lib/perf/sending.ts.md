# `src/frontend/lib/perf/sending.ts`

Sends the buffered records to the backend (contract browser-records).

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
| [`startSending`](#interface-startSending) | function | ×1 | ×1 | Send records from now on. | `src/frontend/lib/perf/sending.ts:18-25` |
| [`whenIdle`](#interface-whenIdle) | function | ×1 | ×1 | Safari has no idle callback: there the timer alone has to do. | `src/frontend/lib/perf/sending.ts:34-37` |

<a id="interface-startSending"></a>

**`startSending`** · `src/frontend/lib/perf/sending.ts:18-25` · function · ×1 files · ×1 uses

```ts
export function startSending(): void
```

Send records from now on.

<a id="interface-whenIdle"></a>

**`whenIdle`** · `src/frontend/lib/perf/sending.ts:34-37` · function · ×1 files · ×1 uses

```ts
export function whenIdle(callback: () => void): void
```

Safari has no idle callback: there the timer alone has to do.
