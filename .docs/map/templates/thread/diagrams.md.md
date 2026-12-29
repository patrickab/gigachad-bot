# `templates/thread/diagrams.md`

Prompt text telling models in chats and agent threads when and how to reply with a diagram or mind map.

The app draws `mermaid` and `markmap` code blocks as pictures, and this limits them to cases where a picture is understood faster than text. The base role of agent threads lists it as a context file, and the plain chat appends it to its system prompt for a turn marked as drawing diagrams.

Consumes:
- The app drawing `mermaid` and `markmap` blocks of replies, with the user's theme applied to Mermaid

Provides:
- When to draw: `mermaid` for how things relate, `markmap` only on request or for a hierarchy too large for bullets
- That Mermaid is written plain, without links, HTML, styling, themes or init blocks

Facts:
- It applies to chat replies only; files, commit messages and messages to other agents keep their own format

## Directory

- [`templates/thread/`](../thread.md)
