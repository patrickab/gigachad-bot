# `src/frontend/hooks/useSmoothText.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](../features/pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSmoothText`](#interface-useSmoothText) | function | ×1 | ×1 | `text` growing steadily while it streams in, instead of jumping with every update; whole as soon as it has caught up. | `src/frontend/hooks/useSmoothText.ts:18-32` |

<a id="interface-useSmoothText"></a>

**`useSmoothText`** · `src/frontend/hooks/useSmoothText.ts:18-32` · function · ×1 files · ×1 uses

```ts
export function useSmoothText(text: string): string
```

`text` growing steadily while it streams in, instead of jumping with every update; whole as soon as it has caught up.

A text first seen shows whole, so does one that changed other than by growing, and every one under reduced motion.
