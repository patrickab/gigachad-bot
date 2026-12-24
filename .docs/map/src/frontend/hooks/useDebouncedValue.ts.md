# `src/frontend/hooks/useDebouncedValue.ts`

React hook that returns a value only after it has stayed unchanged for a given delay

Provides:
- The first value is returned at once; only later changes are delayed

Facts:
- A value with a new identity on every render never settles

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/components/content/pdf/usePdfZoom.ts`](../components/content/pdf/usePdfZoom.ts.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../features/editor/canvas/camera/useCanvasCamera.ts.md)
- [`src/frontend/features/mobile/files/PdfFileView.tsx`](../features/mobile/files/PdfFileView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDebouncedValue`](#interface-useDebouncedValue) | function | ×3 | ×3 | `value` once it has stayed unchanged for `delayMs`. | `src/frontend/hooks/useDebouncedValue.ts:6-13` |

<a id="interface-useDebouncedValue"></a>

**`useDebouncedValue`** · `src/frontend/hooks/useDebouncedValue.ts:6-13` · function · ×3 files · ×3 uses

```ts
export function useDebouncedValue<T>(value: T, delayMs: number): T
```

`value` once it has stayed unchanged for `delayMs`.
