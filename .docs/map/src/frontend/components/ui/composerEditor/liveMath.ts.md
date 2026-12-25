# `src/frontend/components/ui/composerEditor/liveMath.ts`

Shows dollar-delimited formulas in the message draft rendered, and as source while the cursor touches them.

Consumes:
- The markdown language's syntax tree, to leave code alone
- The message renderer's rule for which dollar closes a single-dollar formula
- KaTeX for rendering

Provides:
- Rendering never changes the draft's text; a click on a formula reveals its source

Invariants:
- The rendering must come from a state field: replacements spanning line breaks are not allowed from a view plugin

State:
- The rendered formulas, recomputed on every text, selection or syntax tree change

Facts:
- Draft and sent message still differ for dollars that touch, such as `$x$$y$`, an escaped dollar inside a formula, `$$` math over a blank line, a `<` right before a letter in a formula, and `\( \)`, which the draft leaves as text
- Invalid formulas render as KaTeX's error output instead of throwing
- An empty display formula and an escaped dollar stay plain text

## Directory

- [`src/frontend/components/ui/composerEditor/`](../composerEditor.md)

## Imports

- [`src/frontend/components/content/markdown/math.ts`](../../content/markdown/math.ts.md)

## Imported by

- [`src/frontend/components/ui/ComposerEditor.tsx`](../ComposerEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`liveMath`](#interface-liveMath) | function | ×1 | ×1 | Render `$…$` and `$$…$$` math with KaTeX while no cursor or selection touches it. | `src/frontend/components/ui/composerEditor/liveMath.ts:136-138` |

<a id="interface-liveMath"></a>

**`liveMath`** · `src/frontend/components/ui/composerEditor/liveMath.ts:136-138` · function · ×1 files · ×1 uses

```ts
export function liveMath(): Extension
```

Render `$…$` and `$$…$$` math with KaTeX while no cursor or selection touches it.
