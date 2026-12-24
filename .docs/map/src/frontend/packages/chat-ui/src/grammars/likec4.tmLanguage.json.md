# `src/frontend/packages/chat-ui/src/grammars/likec4.tmLanguage.json`

Syntax-highlighting grammar for LikeC4, the language of the app's architecture diagrams.

Shiki, the highlighter, ships no LikeC4 grammar, so the one from LikeC4's VS Code extension is kept here as a copy.

Provides:
- Token names for LikeC4 code, which the highlighter's theme turns into colors

Invariants:
- It stays an unchanged copy of the upstream grammar, pinned to the LikeC4 version that `src/c4` parses with (1.59.4)

Facts:
- Origin and license (MIT, Denis Davydkov) are recorded in `shikiBundle.ts`, not in this file

## Directory

- [`src/frontend/packages/chat-ui/src/grammars/`](../grammars.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/shikiBundle.ts`](../shikiBundle.ts.md)
