# `src/frontend/components/ui/composerEditor/markdownLanguage.ts`

The markdown language of the draft fields, which loads the grammar of a code fence or HTML tag only when one appears.

It stands in for the ready-made markdown language of CodeMirror, whose import alone brings the HTML, CSS and JavaScript grammars into the page.

Consumes:
- The list of code-fence languages its caller passes in

Provides:
- GitHub-flavoured markdown with sub- and superscript and emoji, for a CodeMirror editor
- A link pasted over selected text makes that text the link's label, unless the selection touches a link, image or URL or cuts through formatting

Invariants:
- Do not import `@codemirror/lang-markdown` here: that loads the HTML, CSS and JavaScript grammars at once

Facts:
- Until a grammar has loaded its text is skipped, then parsed again
- Folding and HTML tag completion are left out, and list keys come from the list editing extension instead

## Directory

- [`src/frontend/components/ui/composerEditor/`](../composerEditor.md)

## Imported by

- [`src/frontend/components/ui/composerEditor/markdownDraft.ts`](markdownDraft.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`draftMarkdown`](#interface-draftMarkdown) | function | ×1 | ×1 | Markdown whose code fences highlight `codeLanguages`. | `src/frontend/components/ui/composerEditor/markdownLanguage.ts:57-70` |

<a id="interface-draftMarkdown"></a>

**`draftMarkdown`** · `src/frontend/components/ui/composerEditor/markdownLanguage.ts:57-70` · function · ×1 files · ×1 uses

```ts
export function draftMarkdown(codeLanguages: readonly LanguageDescription[]): LanguageSupport
```

Markdown whose code fences highlight `codeLanguages`.
