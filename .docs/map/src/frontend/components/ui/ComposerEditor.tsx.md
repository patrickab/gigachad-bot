# `src/frontend/components/ui/ComposerEditor.tsx`

The text editor inside the desktop message composers: a growing markdown field with highlighting and live math.

It wraps CodeMirror so a draft behaves like a controlled text field for its owner while gaining list editing, token colours and rendered formulas. Enter goes to the owner as a submit, never into the text.

Consumes:
- The owner's draft string as the document's truth
- The composer's own list editing, highlighting and live math extensions
- Fence language packages, requested on a fence's first use

Provides:
- Typed changes and replacements through the handle reach the owner with the caret offset; a draft string the owner sets does not echo back
- The owner's key handler runs before every other binding, so open menus can take arrows, Enter or Escape
- A handle to focus, blur and replace a range as if typed

Invariants:
- CodeMirror's state and view packages must resolve to the one copy shared with JupyterLab: a second copy breaks extensions
- Composer keys stay at the highest precedence, above list editing

State:
- The editor instance is created once per mount; later props reach it through compartments and effects

Facts:
- The JavaScript, HTML and CSS parsers are in the bundle of every page with this editor despite their `import()` here: `markdown()` of `@codemirror/lang-markdown` statically imports `lang-html`, which imports the other two
- An outside draft change replaces the whole document, puts the caret at the end and stays out of undo
- Enter is taken even when the owner sends nothing, but not during an IME composition
- Paste is offered to the owner in the capture phase; only preventing it there stops CodeMirror's own paste
- Grammarly is switched off by attributes because it rewrites the DOM behind the editor's back

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/composerEditor/composerHighlighting.ts`](composerEditor/composerHighlighting.ts.md)
- [`src/frontend/components/ui/composerEditor/markdownDraft.ts`](composerEditor/markdownDraft.ts.md)

## Imported by

- [`src/frontend/components/ui/Composer.tsx`](Composer.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../../features/conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/CompletionMenu.tsx`](../../features/conversation/composer/CompletionMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ComposerEditor`](#interface-ComposerEditor) | constant | ×2 | ×2 | A growing markdown editor for a composer's draft, scrolling past `MAX_HEIGHT_PX`. | `src/frontend/components/ui/ComposerEditor.tsx:59-161` |
| [`ComposerEditorHandle`](#interface-ComposerEditorHandle) | interface | ×2 | ×2 | What owners of the editor reach through its ref. | `src/frontend/components/ui/ComposerEditor.tsx:34-39` |

<a id="interface-ComposerEditor"></a>

**`ComposerEditor`** · `src/frontend/components/ui/ComposerEditor.tsx:59-161` · constant · ×2 files · ×2 uses

```tsx
export const ComposerEditor
```

A growing markdown editor for a composer's draft, scrolling past `MAX_HEIGHT_PX`.

<a id="interface-ComposerEditorHandle"></a>

**`ComposerEditorHandle`** · `src/frontend/components/ui/ComposerEditor.tsx:34-39` · interface · ×2 files · ×2 uses

```tsx
export interface ComposerEditorHandle
```

What owners of the editor reach through its ref.
