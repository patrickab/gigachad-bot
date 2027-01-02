# `src/frontend/features/threads/holdInPlace.ts`

Keeps a transcript row at its place on screen while it opens or closes.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imported by

- [`src/frontend/features/pi/ContextRow.tsx`](../pi/ContextRow.tsx.md)
- [`src/frontend/features/threads/FactoryNoticeRows.tsx`](FactoryNoticeRows.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`holdInPlace`](#interface-holdInPlace) | function | ×2 | ×2 | Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by… | `src/frontend/features/threads/holdInPlace.ts:9-27` |

<a id="interface-holdInPlace"></a>

**`holdInPlace`** · `src/frontend/features/threads/holdInPlace.ts:9-27` · function · ×2 files · ×2 uses

```ts
export function holdInPlace(element: HTMLElement)
```

Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by
frame until the layout settles; a wheel, touch or key of the reader ends it.
