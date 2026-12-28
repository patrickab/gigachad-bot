# `src/frontend/lib/perf`

Measures what the user waits for in the web app and sends the timings to the backend as performance records.

Performance on the user's own devices is visible only in the page itself. Views report here when an interaction starts and when its content is shown, and which surface (session, chat, file and so on) is in front; the app's page and the phone UI (through `features/mobile/MobileClient.tsx`) turn recording on, the share and presentation pages do not. Records hold names, sizes and times, never user text, paths or ids.

An interaction starts at the key press or click being handled, in `interactions.ts`, and each of its steps is timed after the next paint. While it runs, `requestHeaders.ts` marks the data layer's requests with its trace, so the backend's records of the same action can be joined to it. `streamMessages.ts` counts the messages the data layer's streams receive, per minute, type and cause. `smoothness.ts` collects long frames, slow inputs and the frames dropped while an answer streams or something scrolls, hands them over once a minute, and samples memory about every 10 minutes. Finished records wait in the bounded buffer of `records.ts`; `sending.ts` sends them about every 30 seconds while the page is idle and no interaction runs, and at once when the page gets hidden, which also drops running interactions. A failed sending is dropped.

## Boundaries

- `requestHeaders.ts`, `streamMessages.ts` and what they import must not load `@/lib/client`, which `lib/clientSetup.ts` sets up through them
- `lib/client` never imports this directory: it calls the hooks of its platform adapter

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                             | Description |
| ------------------------------------------------ | --- |
| [`index.ts`](perf/index.ts.md)                   | Records what the user waits for in the page (contract browser-records): views import this entry to mark their places. |
| [`interactions.ts`](perf/interactions.ts.md)     | Times user interactions from the input event to the paint of each of their steps. |
| [`presses.ts`](perf/presses.ts.md)               | The user's key presses, clicks and touches: when the last one happened and which one is being handled now. |
| [`recording.ts`](perf/recording.ts.md)           | Whether this page load records at all: on only for the app's page and the phone's frame, see `startPageRecording`. |
| [`records.ts`](perf/records.ts.md)               | The bounded buffer of the page's performance records (contract browser-records). |
| [`requestHeaders.ts`](perf/requestHeaders.ts.md) | The two headers that mark every request of the data layer for the performance records (contract browser-records). |
| [`requestTimings.ts`](perf/requestTimings.ts.md) | Which requests ran under an interaction's trace, and how long: from the browser's resource timing. |
| [`sending.ts`](perf/sending.ts.md)               | Sends the buffered records to the backend (contract browser-records). |
| [`smoothness.ts`](perf/smoothness.ts.md)         | Records how smoothly the page runs: long frames, dropped frames, slow inputs and memory. |
| [`streamMessages.ts`](perf/streamMessages.ts.md) | Counts the messages the data layer receives, as one `browser.socket` record per minute, type and cause (contract… |
| [`view.ts`](perf/view.ts.md)                     | What the user has in front: surface, size class, device and whether an answer streams (contract browser-records). |

## Imports from

- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](client.md)
- [`src/frontend/lib/platform/`](platform.md)

## Imported by

- [`src/frontend/app/`](../app.md)
- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/features/ambient/`](../features/ambient.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/conversation/`](../features/conversation.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/editor/canvas/`](../features/editor/canvas.md)
- [`src/frontend/features/editor/diff/`](../features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](../features/editor/pdf.md)
- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/factory/panel/`](../features/factory/panel.md)
- [`src/frontend/features/latex/`](../features/latex.md)
- [`src/frontend/features/mobile/`](../features/mobile.md)
- [`src/frontend/features/mobile/canvas/`](../features/mobile/canvas.md)
- [`src/frontend/features/mobile/chat/`](../features/mobile/chat.md)
- [`src/frontend/features/mobile/factory/`](../features/mobile/factory.md)
- [`src/frontend/features/mobile/files/`](../features/mobile/files.md)
- [`src/frontend/features/mobile/new/`](../features/mobile/new.md)
- [`src/frontend/features/mobile/review/`](../features/mobile/review.md)
- [`src/frontend/features/mobile/sessions/`](../features/mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](../features/mobile/thread.md)
- [`src/frontend/features/mobile/workbench/`](../features/mobile/workbench.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/pi/factory/`](../features/pi/factory.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)
- [`src/frontend/lib/`](../lib.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cancelInteraction`](perf/interactions.ts.md#interface-cancelInteraction) | re-export | ×35 | ×60 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:17` |
| [`cancelInteraction`](perf/interactions.ts.md#interface-cancelInteraction) | function | ×35 | ×60 | Drop a running `name`, e.g. of a picker closed before its preview came. | `src/frontend/lib/perf/interactions.ts:153-155` |
| [`interactionPainted`](perf/interactions.ts.md#interface-interactionPainted) | re-export | ×26 | ×43 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:17` |
| [`interactionPainted`](perf/interactions.ts.md#interface-interactionPainted) | function | ×26 | ×43 | Record `step` of a running `name` after the next paint, once; call it from an effect that committed the step's content. | `src/frontend/lib/perf/interactions.ts:114-123` |
| [`startInteraction`](perf/interactions.ts.md#interface-startInteraction) | re-export | ×20 | ×29 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:17` |
| [`startInteraction`](perf/interactions.ts.md#interface-startInteraction) | function | ×20 | ×29 | Start `name` at the press being handled, else now, in place of a running one; `key` tells two targets apart. | `src/frontend/lib/perf/interactions.ts:91-100` |
| [`showSurface`](perf/view.ts.md#interface-showSurface) | re-export | ×6 | ×6 | from src/frontend/lib/perf/view.ts | `src/frontend/lib/perf/index.ts:19` |
| [`showSurface`](perf/view.ts.md#interface-showSurface) | function | ×6 | ×6 | Note `surface` as shown, with the `count` of what it lists; call from an effect of the view, returns the release. | `src/frontend/lib/perf/view.ts:21-29` |
| [`InteractionName`](perf/interactions.ts.md#interface-InteractionName) | re-export | ×3 | ×3 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:18` |
| [`InteractionName`](perf/interactions.ts.md#interface-InteractionName) | type | ×3 | ×3 |  | `src/frontend/lib/perf/interactions.ts:13-14` |
| [`Surface`](perf/view.ts.md#interface-Surface) | re-export | ×3 | ×3 | from src/frontend/lib/perf/view.ts | `src/frontend/lib/perf/index.ts:20` |
| [`Surface`](perf/view.ts.md#interface-Surface) | type | ×3 | ×3 |  | `src/frontend/lib/perf/view.ts:7-8` |
| [`setStreaming`](perf/index.ts.md#interface-setStreaming) | function | ×3 | ×6 | Note whether an answer streams in the view in front; its frames are counted meanwhile. | `src/frontend/lib/perf/index.ts:34-37` |
| [`handOutTrace`](perf/interactions.ts.md#interface-handOutTrace) | re-export | ×2 | ×2 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:17` |
| [`handOutTrace`](perf/interactions.ts.md#interface-handOutTrace) | function | ×2 | ×2 | Let the running `name` mark the requests from now on, in place of one started after it. | `src/frontend/lib/perf/interactions.ts:103-111` |
| [`isUnwatched`](perf/requestHeaders.ts.md#interface-isUnwatched) | constant | ×2 | ×2 | A preview (the only app served under a base path) or a browser an agent drives. | `src/frontend/lib/perf/requestHeaders.ts:15` |
| [`startPageRecording`](perf/index.ts.md#interface-startPageRecording) | function | ×2 | ×2 | Turn recording on for this page load, which starts `app_load`; a repeated call and the prerender change nothing. | `src/frontend/lib/perf/index.ts:23-31` |
| [`PickerKind`](perf/interactions.ts.md#interface-PickerKind) | re-export | ×1 | ×4 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:18` |
| [`PickerKind`](perf/interactions.ts.md#interface-PickerKind) | type | ×1 | ×4 |  | `src/frontend/lib/perf/interactions.ts:11` |
| [`SearchKind`](perf/interactions.ts.md#interface-SearchKind) | re-export | ×1 | ×1 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:18` |
| [`SearchKind`](perf/interactions.ts.md#interface-SearchKind) | type | ×1 | ×1 |  | `src/frontend/lib/perf/interactions.ts:12` |
| [`countStreamMessage`](perf/streamMessages.ts.md#interface-countStreamMessage) | function | ×1 | ×1 | Count one received message; `eventName`: the event's name where the transport has one. | `src/frontend/lib/perf/streamMessages.ts:61-71` |
| [`requestHeaders`](perf/requestHeaders.ts.md#interface-requestHeaders) | function | ×1 | ×1 | The headers of a request that starts now, with the trace of the newest running interaction or a fresh one. | `src/frontend/lib/perf/requestHeaders.ts:23-36` |

**`cancelInteraction`** · `src/frontend/lib/perf/index.ts:17` · re-export · ×35 files · ×60 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](perf/interactions.ts.md#interface-cancelInteraction)

**`cancelInteraction`** · `src/frontend/lib/perf/interactions.ts:153-155` · function · ×35 files · ×60 uses

```ts
export function cancelInteraction(name: InteractionName): void
```

Drop a running `name`, e.g. of a picker closed before its preview came.

**`interactionPainted`** · `src/frontend/lib/perf/index.ts:17` · re-export · ×26 files · ×43 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](perf/interactions.ts.md#interface-interactionPainted)

**`interactionPainted`** · `src/frontend/lib/perf/interactions.ts:114-123` · function · ×26 files · ×43 uses

```ts
export function interactionPainted(name: InteractionName, step: Step, { key, count }: { key?: string; count?: number } = {}): void
```

Record `step` of a running `name` after the next paint, once; call it from an effect that committed the step's content.

**`startInteraction`** · `src/frontend/lib/perf/index.ts:17` · re-export · ×20 files · ×29 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](perf/interactions.ts.md#interface-startInteraction)

**`startInteraction`** · `src/frontend/lib/perf/interactions.ts:91-100` · function · ×20 files · ×29 uses

```ts
export function startInteraction(name: InteractionName, { key }: { key?: string } = {}): void
```

Start `name` at the press being handled, else now, in place of a running one; `key` tells two targets apart.

**`showSurface`** · `src/frontend/lib/perf/index.ts:19` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/perf/view.ts`](perf/view.ts.md#interface-showSurface)

**`showSurface`** · `src/frontend/lib/perf/view.ts:21-29` · function · ×6 files · ×6 uses

```ts
export function showSurface(surface: Surface, count?: number): () => void
```

Note `surface` as shown, with the `count` of what it lists; call from an effect of the view, returns the release.

**`InteractionName`** · `src/frontend/lib/perf/index.ts:18` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](perf/interactions.ts.md#interface-InteractionName)

**`InteractionName`** · `src/frontend/lib/perf/interactions.ts:13-14` · type · ×3 files · ×3 uses

```ts
export type InteractionName
```

**`Surface`** · `src/frontend/lib/perf/index.ts:20` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/perf/view.ts`](perf/view.ts.md#interface-Surface)

**`Surface`** · `src/frontend/lib/perf/view.ts:7-8` · type · ×3 files · ×3 uses

```ts
export type Surface
```

**`setStreaming`** · `src/frontend/lib/perf/index.ts:34-37` · function · ×3 files · ×6 uses

```ts
export function setStreaming(isStreaming: boolean): void
```

Note whether an answer streams in the view in front; its frames are counted meanwhile.

**`handOutTrace`** · `src/frontend/lib/perf/index.ts:17` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](perf/interactions.ts.md#interface-handOutTrace)

**`handOutTrace`** · `src/frontend/lib/perf/interactions.ts:103-111` · function · ×2 files · ×2 uses

```ts
export function handOutTrace(name: InteractionName): void
```

Let the running `name` mark the requests from now on, in place of one started after it.

**`isUnwatched`** · `src/frontend/lib/perf/requestHeaders.ts:15` · constant · ×2 files · ×2 uses

```ts
export const isUnwatched
```

A preview (the only app served under a base path) or a browser an agent drives.

**`startPageRecording`** · `src/frontend/lib/perf/index.ts:23-31` · function · ×2 files · ×2 uses

```ts
export function startPageRecording(): void
```

Turn recording on for this page load, which starts `app_load`; a repeated call and the prerender change nothing.

**`PickerKind`** · `src/frontend/lib/perf/index.ts:18` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](perf/interactions.ts.md#interface-PickerKind)

**`PickerKind`** · `src/frontend/lib/perf/interactions.ts:11` · type · ×1 files · ×4 uses

```ts
export type PickerKind
```

**`SearchKind`** · `src/frontend/lib/perf/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](perf/interactions.ts.md#interface-SearchKind)

**`SearchKind`** · `src/frontend/lib/perf/interactions.ts:12` · type · ×1 files · ×1 uses

```ts
export type SearchKind
```

**`countStreamMessage`** · `src/frontend/lib/perf/streamMessages.ts:61-71` · function · ×1 files · ×1 uses

```ts
export function countStreamMessage(data: string | ArrayBuffer, eventName?: string): void
```

Count one received message; `eventName`: the event's name where the transport has one.

**`requestHeaders`** · `src/frontend/lib/perf/requestHeaders.ts:23-36` · function · ×1 files · ×1 uses

```ts
export function requestHeaders(): Record<string, string>
```

The headers of a request that starts now, with the trace of the newest running interaction or a fresh one.
