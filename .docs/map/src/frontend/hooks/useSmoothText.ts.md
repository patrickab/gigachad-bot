# `src/frontend/hooks/useSmoothText.ts`

Makes streamed text grow steadily on screen instead of jumping each time a new piece arrives.

The agent engine sends a growing message in intervals, which would make the text appear in jerks. The agent transcript passes such text through this hook, which shows it in small steps until it has caught up.

Consumes:
- The whole text so far, on each render
- The user's reduced-motion setting

Provides:
- The part of the text to show now; the whole text as soon as it has caught up

Invariants:
- A step never ends inside a surrogate pair, so an emoji is not shown broken

State:
- The text shown so far, in component state

Facts:
- The text shows whole at once when first seen, when it changed other than by growing, above 20,000 characters and under reduced motion
- The length limit exists because each 40 ms step renders the text anew
- A step shows 16 % of what is still missing, at least 2 characters, so a large jump takes longer than the 250 ms the constant names
- The timer reads the newest text through a ref, so it is not restarted with every arriving piece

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
