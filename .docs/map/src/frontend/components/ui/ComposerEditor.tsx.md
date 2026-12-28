# `src/frontend/components/ui/ComposerEditor.tsx`

The text editor inside the desktop message composers: a growing markdown field with highlighting and live math.

It wraps CodeMirror so a draft behaves like a controlled text field for its owner while gaining list editing, token colours and rendered formulas. Enter goes to the owner as a submit, never into the text.

Consumes:
- The owner's draft string as the document's truth
- The shared markdown draft setup, which brings list editing, highlighting, live math, undo and fence languages loaded on first use

Provides:
- Typed changes and replacements through the handle reach the owner with the caret offset; a draft string the owner sets does not echo back
- A submit tells the owner which key sent it: Enter or Ctrl+Enter, or Alt+Enter
- The owner's key handler runs before every other binding, so open menus can take arrows, Enter or Escape
- A handle to focus, blur and replace a range as if typed

Invariants:
- CodeMirror's state and view packages must resolve to the one copy shared with JupyterLab: a second copy breaks extensions
- Composer keys stay at the highest precedence, above list editing
- The effect that creates the editor stays the first of the layout effects that reach it: the later ones fill in value and settings on mount

State:
- The editor instance is created once per mount; later props reach it through compartments and effects

Facts:
- An outside draft change replaces the whole document, puts the caret at the end and stays out of undo
- Enter is taken even when the owner sends nothing, but not during an IME composition
- Paste is offered to the owner in the capture phase; only preventing it there stops CodeMirror's own paste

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
| [`ComposerEditor`](#interface-ComposerEditor) | constant | ×2 | ×2 | A markdown editor for a composer's draft that grows with its text. Changed props keep caret and undo history. | `src/frontend/components/ui/ComposerEditor.tsx:62-147` |
| [`ComposerEditorHandle`](#interface-ComposerEditorHandle) | interface | ×2 | ×2 |  | `src/frontend/components/ui/ComposerEditor.tsx:32-37` |
| [`SubmitKey`](#interface-SubmitKey) | type | ×1 | ×1 | What submitted the draft: Enter or Ctrl+Enter, or Alt+Enter. | `src/frontend/components/ui/ComposerEditor.tsx:40` |

<a id="interface-ComposerEditor"></a>

**`ComposerEditor`** · `src/frontend/components/ui/ComposerEditor.tsx:62-147` · constant · ×2 files · ×2 uses

```tsx
export const ComposerEditor
```

A markdown editor for a composer's draft that grows with its text. Changed props keep caret and undo history.

<a id="interface-ComposerEditorHandle"></a>

**`ComposerEditorHandle`** · `src/frontend/components/ui/ComposerEditor.tsx:32-37` · interface · ×2 files · ×2 uses

```tsx
export interface ComposerEditorHandle
```

<a id="interface-SubmitKey"></a>

**`SubmitKey`** · `src/frontend/components/ui/ComposerEditor.tsx:40` · type · ×1 files · ×1 uses

```tsx
export type SubmitKey
```

What submitted the draft: Enter or Ctrl+Enter, or Alt+Enter.
