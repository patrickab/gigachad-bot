# `src/frontend/lib/perf/presses.ts`

The user's key presses, clicks and touches: when the last one happened and which one is being handled now.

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
| [`listenForPresses`](#interface-listenForPresses) | function | ×1 | ×1 |  | `src/frontend/lib/perf/presses.ts:11-13` |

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

**`listenForPresses`** · `src/frontend/lib/perf/presses.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function listenForPresses(): void
```
