# `src/frontend/packages/chat-ui/src/shikiBundle.ts`

The syntax highlighter's core and the list of languages it can color, each language loaded only when needed.

The highlighter (Shiki) and its grammars, the rules by which it reads a language, are large. The core stays out of the page bundle and loads with the first highlighted code block, each grammar with the first block of its language.

Consumes:
- Shiki's core, its JavaScript regex engine and its grammars
- The vendored LikeC4 grammar

Provides:
- The languages and short names a code fence can use, and how to load the grammar of each
- The one theme code blocks use

Invariants:
- It is only imported dynamically; a static import would pull Shiki into the page bundle
- The first name of an entry is the name Shiki registers the grammar under, otherwise its blocks fall back to plain text
- A language without an entry shows as plain text, even when another grammar embeds it
- The vendored LikeC4 grammar must match the LikeC4 version `src/c4` parses with

Facts:
- A grammar brings the grammars it embeds: Ruby alone brings nineteen others (about 1.9 MB minified), C++ about 0.9 MB
- The JSON import attribute on the LikeC4 grammar lets Node load it from the package

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/grammars/likec4.tmLanguage.json`](grammars/likec4.tmLanguage.json.md)
- [`src/frontend/packages/chat-ui/src/schemeTheme.ts`](schemeTheme.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/syntaxHighlighting.ts`](syntaxHighlighting.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GrammarSource`](#interface-GrammarSource) | interface | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/shikiBundle.ts:9-13` |
| [`createHighlighterCore`](#interface-createHighlighterCore) | re-export | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/shikiBundle.ts:3` |
| [`createJavaScriptRegexEngine`](#interface-createJavaScriptRegexEngine) | re-export | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/shikiBundle.ts:4` |
| [`grammarSources`](#interface-grammarSources) | constant | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/shikiBundle.ts:24-61` |
| [`hastToHtml`](#interface-hastToHtml) | re-export | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/shikiBundle.ts:3` |
| [`themes`](#interface-themes) | constant | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/shikiBundle.ts:7` |

<a id="interface-GrammarSource"></a>

**`GrammarSource`** · `src/frontend/packages/chat-ui/src/shikiBundle.ts:9-13` · interface · ×1 files · ×2 uses

```ts
export interface GrammarSource
```

<a id="interface-createHighlighterCore"></a>

**`createHighlighterCore`** · `src/frontend/packages/chat-ui/src/shikiBundle.ts:3` · re-export · ×0 files · ×0 uses

<a id="interface-createJavaScriptRegexEngine"></a>

**`createJavaScriptRegexEngine`** · `src/frontend/packages/chat-ui/src/shikiBundle.ts:4` · re-export · ×0 files · ×0 uses

<a id="interface-grammarSources"></a>

**`grammarSources`** · `src/frontend/packages/chat-ui/src/shikiBundle.ts:24-61` · constant · ×0 files · ×0 uses

```ts
export const grammarSources: GrammarSource[]
```

<a id="interface-hastToHtml"></a>

**`hastToHtml`** · `src/frontend/packages/chat-ui/src/shikiBundle.ts:3` · re-export · ×0 files · ×0 uses

<a id="interface-themes"></a>

**`themes`** · `src/frontend/packages/chat-ui/src/shikiBundle.ts:7` · constant · ×0 files · ×0 uses

```ts
export const themes
```
