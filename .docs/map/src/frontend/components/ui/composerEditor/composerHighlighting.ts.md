# `src/frontend/components/ui/composerEditor/composerHighlighting.ts`

Colours the message draft as markdown while typing and marks skills, commands and file mentions in it.

Consumes:
- The markdown language's syntax tree in the editor
- The list of known command names, which can grow after the editor has started
- The app's theme and code colour variables, so light and dark both work

Provides:
- Command words are marked only when known; skill words and mentions are marked by their form alone
- List lines are slightly indented

Invariants:
- Nothing inside inline code or code blocks is marked
- Marks start only at the text's start or after whitespace and exclude trailing punctuation

Facts:
- Marking is visual only: whether a skill or file exists is not checked
- The whole draft is scanned on each change, acceptable only because drafts are small
- The skill icon's paths are copied from lucide, because marks render outside React

## Directory

- [`src/frontend/components/ui/composerEditor/`](../composerEditor.md)

## Imports

- [`src/frontend/components/ui/composerEditor/markdownLanguage.ts`](markdownLanguage.ts.md)

## Imported by

- [`src/frontend/components/ui/ComposerEditor.tsx`](../ComposerEditor.tsx.md)
- [`src/frontend/components/ui/composerEditor/markdownDraft.ts`](markdownDraft.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`composerCommandNames`](#interface-composerCommandNames) | constant | ×1 | ×1 | The names shown as commands (`/compact`) and, with the prefix `skill:`, as skills (`$review` opening the draft). | `src/frontend/components/ui/composerEditor/composerHighlighting.ts:9-12` |
| [`composerHighlighting`](#interface-composerHighlighting) | function | ×1 | ×1 | Needs a markdown language in the editor. | `src/frontend/components/ui/composerEditor/composerHighlighting.ts:167-169` |

<a id="interface-composerCommandNames"></a>

**`composerCommandNames`** · `src/frontend/components/ui/composerEditor/composerHighlighting.ts:9-12` · constant · ×1 files · ×1 uses

```ts
export const composerCommandNames
```

The names shown as commands (`/compact`) and, with the prefix `skill:`, as skills (`$review` opening the draft).

<a id="interface-composerHighlighting"></a>

**`composerHighlighting`** · `src/frontend/components/ui/composerEditor/composerHighlighting.ts:167-169` · function · ×1 files · ×1 uses

```ts
export function composerHighlighting(): Extension
```

Needs a markdown language in the editor.
