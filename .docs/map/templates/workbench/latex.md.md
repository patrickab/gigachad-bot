# `templates/workbench/latex.md`

Instructions for the agent that edits a LaTeX project beside its live PDF: papers, slide decks and letters.

The user edits in Neovim while the agent works on the same files and the app rebuilds the PDF. Beside editing rules it holds the slide rules all themes share, and how to move a deck from the draft theme to the polished one.

Consumes:
- A first message that names the project folder, its root file and the folder of the template sets
- The `STYLE.md`, `skeleton.tex` and `template.toml` of the template sets

Provides:
- The prompt of the workbench role for LaTeX
- The slide rules every theme follows; a theme's `STYLE.md` adds only its own

Invariants:
- The formats of the first message and of a selection (`file:start-end` with quoted lines) must match what the app sends
- Every `.tex` file except the root starts with a `% !TEX root` line
- The agent never compiles: the PDF rebuilds by itself on a file change

Facts:
- Switching themes stays buildable only because the agent converts macros the new theme lacks, as this prompt tells it to; nothing in the templates enforces it
- The agent must read a file again before each edit, since the user saves from Neovim meanwhile
- A folder with a `.lco` file is treated as a letter

## Directory

- [`templates/workbench/`](../workbench.md)
