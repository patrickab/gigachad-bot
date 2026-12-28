# `src/frontend/components/ui/composerEditor/markdownDraft.ts`

The markdown editing setup shared by the message box and the in-place editing of rendered text.

Consumes:
- The CodeMirror language packages, one per code-fence language, each imported when a fence first names it

Provides:
- One extension list with markdown parsing, list and pair editing, highlighting, live math, undo and line wrapping

Invariants:
- A host's own keys go to the highest precedence, since the shared list editing already runs at high precedence

Facts:
- A fence language missing from the list here gets no syntax colours
- Grammarly is switched off by attributes because it rewrites the DOM behind the editor's back

## Directory

- [`src/frontend/components/ui/composerEditor/`](../composerEditor.md)

## Imports

- [`src/frontend/components/ui/composerEditor/composerHighlighting.ts`](composerHighlighting.ts.md)
- [`src/frontend/components/ui/composerEditor/liveMath.ts`](liveMath.ts.md)
- [`src/frontend/components/ui/composerEditor/markdownEditing.ts`](markdownEditing.ts.md)
- [`src/frontend/components/ui/composerEditor/markdownLanguage.ts`](markdownLanguage.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/BlockLayer.tsx`](../../content/markdown/BlockLayer.tsx.md)
- [`src/frontend/components/ui/ComposerEditor.tsx`](../ComposerEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MARKDOWN_DRAFT`](#interface-MARKDOWN_DRAFT) | constant | ×2 | ×2 | Its keys run at `Prec.high`: a field's own keys need `Prec.highest` to come first. | `src/frontend/components/ui/composerEditor/markdownDraft.ts:33-43` |

<a id="interface-MARKDOWN_DRAFT"></a>

**`MARKDOWN_DRAFT`** · `src/frontend/components/ui/composerEditor/markdownDraft.ts:33-43` · constant · ×2 files · ×2 uses

```ts
export const MARKDOWN_DRAFT: Extension[]
```

Its keys run at `Prec.high`: a field's own keys need `Prec.highest` to come first.
