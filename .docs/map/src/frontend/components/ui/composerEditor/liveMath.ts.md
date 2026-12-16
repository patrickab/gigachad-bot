# `src/frontend/components/ui/composerEditor/liveMath.ts`

Composer live math: `$…$` and `$$…$$` render with KaTeX in place while no cursor or selection touches them, and show…

## Directory

- [`src/frontend/components/ui/composerEditor/`](../composerEditor.md)

## Imported by

- [`src/frontend/components/ui/ComposerEditor.tsx`](../ComposerEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`liveMath`](#interface-liveMath) | function | ×1 | ×1 | Render `$…$` and `$$…$$` math with KaTeX while no cursor or selection touches it. | `src/frontend/components/ui/composerEditor/liveMath.ts:149-151` |

<a id="interface-liveMath"></a>

**`liveMath`** · `src/frontend/components/ui/composerEditor/liveMath.ts:149-151` · function · ×1 files · ×1 uses

```ts
export function liveMath(): Extension
```

Render `$…$` and `$$…$$` math with KaTeX while no cursor or selection touches it.
