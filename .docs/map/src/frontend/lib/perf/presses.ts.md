# `src/frontend/lib/perf/presses.ts`

Notes when the user last pressed a key, clicked or touched, to tell user-caused work from background work.

Consumes:
- Trusted keydown, pointerdown and click events of the window, listened for in the capture phase

Provides:
- The time of the press being handled now, undefined outside its handling
- Whether a press happened within the last second

Invariants:
- Events made by scripts (not trusted) never count as a press

State:
- The last press's time and the press being handled, in module variables

Facts:
- A press counts as handled only until the next task, since the browser sends all events of one press in one task
- The event's own timestamp is kept so that the wait for a busy main thread is counted

## Directory

- [`src/frontend/lib/perf/`](../perf.md)

## Imported by

- [`src/frontend/lib/perf/index.ts`](index.ts.md)
- [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md)
- [`src/frontend/lib/perf/requestHeaders.ts`](requestHeaders.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handledPressAt`](#interface-handledPressAt) | function | ×1 | ×1 | When the press being handled happened, undefined outside the handling of one. | `src/frontend/lib/perf/presses.ts:26-28` |
| [`isPressRecent`](#interface-isPressRecent) | function | ×1 | ×1 |  | `src/frontend/lib/perf/presses.ts:30-32` |
| [`listenForPresses`](#interface-listenForPresses) | function | ×1 | ×1 |  | `src/frontend/lib/perf/presses.ts:9-12` |

<a id="interface-handledPressAt"></a>

**`handledPressAt`** · `src/frontend/lib/perf/presses.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function handledPressAt(): number | undefined
```

When the press being handled happened, undefined outside the handling of one.

<a id="interface-isPressRecent"></a>

**`isPressRecent`** · `src/frontend/lib/perf/presses.ts:30-32` · function · ×1 files · ×1 uses

```ts
export function isPressRecent(): boolean
```

<a id="interface-listenForPresses"></a>

**`listenForPresses`** · `src/frontend/lib/perf/presses.ts:9-12` · function · ×1 files · ×1 uses

```ts
export function listenForPresses(): void
```
