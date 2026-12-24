# `src/frontend/packages/chat-ui/src/shikiBundle.ts`

The syntax highlighter with all supported programming languages, packed as one part that loads on first use.

Shiki and its grammars are large, so they stay out of the page bundle and load with the first highlighted code block.

Consumes:
- Shiki's core, its JavaScript regex engine and its grammars
- The vendored LikeC4 grammar

Provides:
- The languages code blocks can highlight, and the one theme they use

Invariants:
- It is only imported dynamically; a static import would pull every grammar into the page bundle

Facts:
- The first code block of any language loads and registers all grammars at once (about 2.6 MB minified), which blocks the page while they register
- Grammars listed here bring others they embed: Ruby alone brings some thirty, so Lua, GraphQL, Haml, GLSL and regex are highlighted without being listed
- Short names such as `ts` or `py` are mapped in `syntaxHighlighting.ts`, not here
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
