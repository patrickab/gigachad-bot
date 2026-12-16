# `src/frontend/hooks/useFrameThemeName.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useThemeName.ts`](useThemeName.ts.md)
- [`src/frontend/lib/palette.ts`](../lib/palette.ts.md)
- [`src/frontend/lib/themeTransition.ts`](../lib/themeTransition.ts.md)

## Imported by

- [`src/frontend/features/learn/LearnProvider.tsx`](../features/learn/LearnProvider.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFrameThemeName`](#interface-useFrameThemeName) | function | ×1 | ×1 | Theme to send an embedded frame: flips only once the color switch's reveal runs (`afterColorReveal`). | `src/frontend/hooks/useFrameThemeName.ts:9-14` |

<a id="interface-useFrameThemeName"></a>

**`useFrameThemeName`** · `src/frontend/hooks/useFrameThemeName.ts:9-14` · function · ×1 files · ×1 uses

```ts
export function useFrameThemeName(): ThemeName
```

Theme to send an embedded frame: flips only once the color switch's reveal runs (`afterColorReveal`).
