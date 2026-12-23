# `src/frontend/components/content/markdown/boxGlyphs.ts`

Box characters models type for tasks (☐ ☑ ⬜ ✅) shown as the checkboxes `- [ ]` gives.

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TASK_CHECKBOX`](#interface-TASK_CHECKBOX) | constant | ×1 | ×1 | Selects task checkboxes, which have a `[ ]` in the source. | `src/frontend/components/content/markdown/boxGlyphs.ts:20` |
| [`remarkBoxGlyphs`](#interface-remarkBoxGlyphs) | function | ×1 | ×1 | Remark plugin: box characters become read-only checkboxes. | `src/frontend/components/content/markdown/boxGlyphs.ts:69-71` |

<a id="interface-TASK_CHECKBOX"></a>

**`TASK_CHECKBOX`** · `src/frontend/components/content/markdown/boxGlyphs.ts:20` · constant · ×1 files · ×1 uses

```ts
export const TASK_CHECKBOX
```

Selects task checkboxes, which have a `[ ]` in the source.

<a id="interface-remarkBoxGlyphs"></a>

**`remarkBoxGlyphs`** · `src/frontend/components/content/markdown/boxGlyphs.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function remarkBoxGlyphs()
```

Remark plugin: box characters become read-only checkboxes.
