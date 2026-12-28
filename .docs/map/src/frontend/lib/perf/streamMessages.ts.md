# `src/frontend/lib/perf/streamMessages.ts`

Counts the messages the data layer receives, as one `browser.socket` record per minute, type and cause. Never import…

## Directory

- [`src/frontend/lib/perf/`](../perf.md)

## Imports

- [`src/frontend/lib/perf/recording.ts`](recording.ts.md)
- [`src/frontend/lib/perf/records.ts`](records.ts.md)
- [`src/frontend/lib/perf/requestHeaders.ts`](requestHeaders.ts.md)

## Imported by

- [`src/frontend/lib/clientSetup.ts`](../clientSetup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`countStreamMessage`](#interface-countStreamMessage) | function | ×1 | ×1 | Count one received message; `eventName` is set where the transport names its events. | `src/frontend/lib/perf/streamMessages.ts:59-69` |

<a id="interface-countStreamMessage"></a>

**`countStreamMessage`** · `src/frontend/lib/perf/streamMessages.ts:59-69` · function · ×1 files · ×1 uses

```ts
export function countStreamMessage(data: string | ArrayBuffer, eventName?: string): void
```

Count one received message; `eventName` is set where the transport names its events.
