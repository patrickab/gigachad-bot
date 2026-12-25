# `src/frontend/packages/chat-ui/src/schemeTheme.ts`

The color theme for highlighted code, matching the user's Neovim colors.

Shiki, the syntax highlighter, needs a theme that assigns a color to each kind of token. This one assigns the shared scheme's CSS variables, so code in chat looks like code in Neovim and the notebook.

Consumes:
- The `--nb-syn-*` color variables, with the plain text color as fallback
- The host's diff colors for added and removed lines

Provides:
- One theme for dark and light: a scheme switch recolors code without highlighting again

Invariants:
- Colors stay CSS variables; a literal color would be the same in both modes

Facts:
- It is registered as a dark theme although it serves both modes

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/shikiBundle.ts`](shikiBundle.ts.md)
- [`src/frontend/packages/chat-ui/src/syntaxHighlighting.ts`](syntaxHighlighting.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SCHEME_THEME`](#interface-SCHEME_THEME) | constant | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/schemeTheme.ts:5` |
| [`schemeTheme`](#interface-schemeTheme) | constant | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/schemeTheme.ts:20-33` |

<a id="interface-SCHEME_THEME"></a>

**`SCHEME_THEME`** · `src/frontend/packages/chat-ui/src/schemeTheme.ts:5` · constant · ×1 files · ×1 uses

```ts
export const SCHEME_THEME
```

<a id="interface-schemeTheme"></a>

**`schemeTheme`** · `src/frontend/packages/chat-ui/src/schemeTheme.ts:20-33` · constant · ×1 files · ×1 uses

```ts
export const schemeTheme: ThemeRegistration
```
