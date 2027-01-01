# `src/frontend/components/ui/composerEditor/typingBurst.ts`

Joins keys that arrive faster than pictures, as a dictation program types them: each changes the editor's state and is…

## Directory

- [`src/frontend/components/ui/composerEditor/`](../composerEditor.md)

## Imports

- [`src/frontend/components/ui/composerEditor/markdownEditing.ts`](markdownEditing.ts.md)

## Imported by

- [`src/frontend/components/ui/ComposerEditor.tsx`](../ComposerEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TypingBurst`](#interface-TypingBurst) | class | ×1 | ×3 | The keys of one editor that are typed but not drawn. Whoever reads or changes `view` itself calls `draw` first. | `src/frontend/components/ui/composerEditor/typingBurst.ts:18-84` |
| [`reportedTyping`](#interface-reportedTyping) | constant | ×1 | ×1 | Marks a change of the editor that `onTyped` has already reported. | `src/frontend/components/ui/composerEditor/typingBurst.ts:15` |

<a id="interface-TypingBurst"></a>

**`TypingBurst`** · `src/frontend/components/ui/composerEditor/typingBurst.ts:18-84` · class · ×1 files · ×3 uses

```ts
export class TypingBurst
```

The keys of one editor that are typed but not drawn. Whoever reads or changes `view` itself calls `draw` first.

<a id="interface-reportedTyping"></a>

**`reportedTyping`** · `src/frontend/components/ui/composerEditor/typingBurst.ts:15` · constant · ×1 files · ×1 uses

```ts
export const reportedTyping
```

Marks a change of the editor that `onTyped` has already reported.
