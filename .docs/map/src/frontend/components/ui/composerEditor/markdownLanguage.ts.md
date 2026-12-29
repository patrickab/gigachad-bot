# `src/frontend/components/ui/composerEditor/markdownLanguage.ts`

The markdown language of the draft fields, which loads the grammar of a code fence or HTML tag only when one appears.

It stands in for the ready-made markdown language of CodeMirror, whose import alone brings the HTML, CSS and JavaScript grammars into the page.

Consumes:
- The list of code-fence languages its caller passes in

Provides:
- GitHub-flavoured markdown with sub- and superscript and emoji, for a CodeMirror editor
- A link pasted over selected text makes that text the link's label, unless the selection touches a link, image or URL or cuts through formatting
- Where a draft holds inline code and code blocks, which the draft highlighting and live math leave alone

Invariants:
- Do not import `@codemirror/lang-markdown` here: that loads the HTML, CSS and JavaScript grammars at once

Facts:
- Until a grammar has loaded its text is skipped, then parsed again
- Folding and HTML tag completion are left out, and list keys come from the list editing extension instead

## Directory

- [`src/frontend/components/ui/composerEditor/`](../composerEditor.md)

## Imported by

- [`src/frontend/components/ui/composerEditor/composerHighlighting.ts`](composerHighlighting.ts.md)
- [`src/frontend/components/ui/composerEditor/liveMath.ts`](liveMath.ts.md)
- [`src/frontend/components/ui/composerEditor/markdownDraft.ts`](markdownDraft.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`codeRanges`](#interface-codeRanges) | function | ×2 | ×2 | Inline code and code blocks, in document order. | `src/frontend/components/ui/composerEditor/markdownLanguage.ts:53-63` |
| [`draftMarkdown`](#interface-draftMarkdown) | function | ×1 | ×1 |  | `src/frontend/components/ui/composerEditor/markdownLanguage.ts:65-78` |

<a id="interface-codeRanges"></a>

**`codeRanges`** · `src/frontend/components/ui/composerEditor/markdownLanguage.ts:53-63` · function · ×2 files · ×2 uses

```ts
export function codeRanges(state: EditorState): { from: number; to: number }[]
```

Inline code and code blocks, in document order.

<a id="interface-draftMarkdown"></a>

**`draftMarkdown`** · `src/frontend/components/ui/composerEditor/markdownLanguage.ts:65-78` · function · ×1 files · ×1 uses

```ts
export function draftMarkdown(codeLanguages: readonly LanguageDescription[]): LanguageSupport
```
