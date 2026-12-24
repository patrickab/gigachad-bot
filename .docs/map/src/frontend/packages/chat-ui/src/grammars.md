# `src/frontend/packages/chat-ui/src/grammars`

Syntax-highlighting grammars for code languages that the app's highlighter does not ship itself.

The highlighter, Shiki, has no grammar for LikeC4, the language of the app's architecture diagrams, so a copy of the one from LikeC4's VS Code extension is kept here. The chat UI's highlighter setup loads it and records its origin and license.

## Boundaries

- The LikeC4 grammar stays an unchanged copy of upstream, at the LikeC4 version `src/c4` parses with

## Parent

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`likec4.tmLanguage.json`](grammars/likec4.tmLanguage.json.md) | Syntax-highlighting grammar for LikeC4, the language of the app's architecture diagrams. |

## Imported by

- [`src/frontend/packages/chat-ui/src/`](../src.md)
