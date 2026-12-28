# `src/frontend/components/content/markdown/boxGlyphs.ts`

Shows box characters such as ☐ and ☑ in model-written markdown as real checkboxes.

Consumes:
- The parsed markdown tree, of which only text nodes are read, so code stays untouched

Provides:
- A markdown plugin that turns box characters into read-only checkboxes
- The selector that tells real task checkboxes from these converted ones

Invariants:
- Converted boxes must carry `readonly`: no `[ ]` in the source stands behind them, and counting them as tasks would shift every task index
- Code that counts or toggles tasks must use the exported selector

Facts:
- `readonly` is the marker because the sanitizer drops `aria-label`
- ☐ ☑ ☒ always become a box; ⬜ and 🔲 only at the start of a list item
- ✅ ✔ ✓ become a box only at the start of a list item in a list that also holds an open box, since alone they mark a pro or a result

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TASK_CHECKBOX`](#interface-TASK_CHECKBOX) | constant | ×1 | ×1 | Selects the checkboxes that have a `[ ]` in the source: `readonly` marks the others, as the sanitizer drops other… | `src/frontend/components/content/markdown/boxGlyphs.ts:19` |
| [`remarkBoxGlyphs`](#interface-remarkBoxGlyphs) | function | ×1 | ×1 | Remark plugin: box characters become read-only checkboxes. | `src/frontend/components/content/markdown/boxGlyphs.ts:68-70` |

<a id="interface-TASK_CHECKBOX"></a>

**`TASK_CHECKBOX`** · `src/frontend/components/content/markdown/boxGlyphs.ts:19` · constant · ×1 files · ×1 uses

```ts
export const TASK_CHECKBOX
```

Selects the checkboxes that have a `[ ]` in the source: `readonly` marks the others, as the sanitizer drops other attributes.

<a id="interface-remarkBoxGlyphs"></a>

**`remarkBoxGlyphs`** · `src/frontend/components/content/markdown/boxGlyphs.ts:68-70` · function · ×1 files · ×1 uses

```ts
export function remarkBoxGlyphs()
```

Remark plugin: box characters become read-only checkboxes.
