# `templates/workbench/markdown.md`

Instructions for the agent that edits a Markdown document, Mermaid diagram or mind map beside it.

Consumes:
- A first message `File: <path>` and selections as `file:start-end` with quoted lines

Provides:
- The prompt of the workbench role for Markdown

Invariants:
- The formats of the first message and of a selection must match what the app sends
- Diagram and mind map documents stay Markdown with one fenced `mermaid` or `markmap` block

Facts:
- The agent must read the file again before each edit, since the user saves from Neovim meanwhile

## Directory

- [`templates/workbench/`](../workbench.md)
