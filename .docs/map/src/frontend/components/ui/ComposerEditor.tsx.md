# `src/frontend/components/ui/ComposerEditor.tsx`

The draft editor of every composer: one CodeMirror 6 editor in markdown mode, controlled by its owner's draft string.

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/composerEditor/composerHighlighting.ts`](composerEditor/composerHighlighting.ts.md)
- [`src/frontend/components/ui/composerEditor/liveMath.ts`](composerEditor/liveMath.ts.md)
- [`src/frontend/components/ui/composerEditor/markdownEditing.ts`](composerEditor/markdownEditing.ts.md)

## Imported by

- [`src/frontend/components/ui/Composer.tsx`](Composer.tsx.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](../../features/chat/composer/ChatInput.tsx.md)
- [`src/frontend/features/chat/composer/CompletionMenu.tsx`](../../features/chat/composer/CompletionMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ComposerEditor`](#interface-ComposerEditor) | constant | ×2 | ×2 | A growing markdown editor for a composer's draft, scrolling past `MAX_HEIGHT_PX`. | `src/frontend/components/ui/ComposerEditor.tsx:102-203` |
| [`ComposerEditorHandle`](#interface-ComposerEditorHandle) | interface | ×2 | ×2 | What owners of the editor reach through its ref. | `src/frontend/components/ui/ComposerEditor.tsx:77-82` |

<a id="interface-ComposerEditor"></a>

**`ComposerEditor`** · `src/frontend/components/ui/ComposerEditor.tsx:102-203` · constant · ×2 files · ×2 uses

```tsx
export const ComposerEditor
```

A growing markdown editor for a composer's draft, scrolling past `MAX_HEIGHT_PX`.

<a id="interface-ComposerEditorHandle"></a>

**`ComposerEditorHandle`** · `src/frontend/components/ui/ComposerEditor.tsx:77-82` · interface · ×2 files · ×2 uses

```tsx
export interface ComposerEditorHandle
```

What owners of the editor reach through its ref.
