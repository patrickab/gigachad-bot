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

Facts:
- A grammar brings the grammars it embeds: Ruby alone brings some thirty (about 1.9 MB minified), C++ about 0.9 MB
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
| [`createHighlighterCore`](#interface-createHighlighterCore) | re-export | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/shikiBundle.ts:3` |
| [`createJavaScriptRegexEngine`](#interface-createJavaScriptRegexEngine) | re-export | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/shikiBundle.ts:4` |
| [`hastToHtml`](#interface-hastToHtml) | re-export | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/shikiBundle.ts:3` |
| [`langs`](#interface-langs) | constant | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/shikiBundle.ts:42-74` |
| [`themes`](#interface-themes) | constant | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/shikiBundle.ts:40` |

<a id="interface-createHighlighterCore"></a>

**`createHighlighterCore`** · `src/frontend/packages/chat-ui/src/shikiBundle.ts:3` · re-export · ×0 files · ×0 uses

<a id="interface-createJavaScriptRegexEngine"></a>

**`createJavaScriptRegexEngine`** · `src/frontend/packages/chat-ui/src/shikiBundle.ts:4` · re-export · ×0 files · ×0 uses

<a id="interface-hastToHtml"></a>

**`hastToHtml`** · `src/frontend/packages/chat-ui/src/shikiBundle.ts:3` · re-export · ×0 files · ×0 uses

<a id="interface-langs"></a>

**`langs`** · `src/frontend/packages/chat-ui/src/shikiBundle.ts:42-74` · constant · ×0 files · ×0 uses

```ts
export const langs
```

<a id="interface-themes"></a>

**`themes`** · `src/frontend/packages/chat-ui/src/shikiBundle.ts:40` · constant · ×0 files · ×0 uses

```ts
export const themes
```
