# `src/frontend/lib/twoFingerGesture.ts`

Two-finger pinch and pan on a surface that pans and zooms. One-finger input underneath is left untouched. Free of React…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/hooks/useTwoFingerGesture.ts`](../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/lib/repo-map/canvas.ts`](repo-map/canvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`listenToTwoFingerGesture`](#interface-listenToTwoFingerGesture) | function | ×2 | ×2 | Follows two fingers that land on the element. Returns what ends it. | `src/frontend/lib/twoFingerGesture.ts:19-78` |
| [`TwoFingerGesture`](#interface-TwoFingerGesture) | interface | ×1 | ×1 |  | `src/frontend/lib/twoFingerGesture.ts:9-16` |

<a id="interface-listenToTwoFingerGesture"></a>

**`listenToTwoFingerGesture`** · `src/frontend/lib/twoFingerGesture.ts:19-78` · function · ×2 files · ×2 uses

```ts
export function listenToTwoFingerGesture<S>(el: HTMLElement, { ignoreTarget, begin, update }: TwoFingerGesture<S>): () => void
```

Follows two fingers that land on the element. Returns what ends it.

<a id="interface-TwoFingerGesture"></a>

**`TwoFingerGesture`** · `src/frontend/lib/twoFingerGesture.ts:9-16` · interface · ×1 files · ×1 uses

```ts
export interface TwoFingerGesture<S>
```
