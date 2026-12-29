# `src/frontend/lib/perf/streamMessages.ts`

Counts the live-stream messages the web app receives, as one performance record per minute, type and cause.

Consumes:
- Each received message, passed in by the data layer's setup
- The record buffer and whether the current work is user-caused

Provides:
- `browser.socket` records with the number and bytes of messages

Invariants:
- Never import the data layer here: it counts through this file, which runs before that is set up
- Of a message's content only a type name enters a record: the event name or the leading `type` field, else `other`, and `binary` for unnamed binary data

State:
- Counts of the open one-minute window, started by its first message

Facts:
- The window also ends on any visibility change and on page hide; those listeners are capturing so the counts are added before the sending listeners run
- UTF-8 length is counted in place, because encoding a message only to measure it would copy it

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
