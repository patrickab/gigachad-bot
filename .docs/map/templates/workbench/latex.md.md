# `templates/workbench/latex.md`

Instructions for the agent that edits a LaTeX project beside its live PDF: papers, slide decks and letters.

The user edits in Neovim while the agent works on the same files and the app rebuilds the PDF. Beside editing rules it holds the slide rules all themes share, and how to move a deck from the draft theme to the polished one.

Consumes:
- A first message that names the project folder, its root file when one is known and the folder of the template sets
- The `STYLE.md`, `skeleton.tex` and `template.toml` of the template sets

Provides:
- The prompt of the workbench role for LaTeX
- The slide rules every theme follows; a theme's `STYLE.md` adds its own and repeats some of these

Invariants:
- The formats of the first message and of a selection (`file:start-end` with quoted lines) must match what the app sends
- The agent starts every new `.tex` file it creates with a `% !TEX root` line; an existing file can lack it, since the app then looks for a root document in the file and its folder
- The agent never compiles: the PDF rebuilds by itself on a file change

Facts:
- Switching themes stays buildable only because the agent converts macros the new theme lacks, as this prompt tells it to; nothing in the templates enforces it
- The agent must read a file again before each edit, since the user saves from Neovim meanwhile
- A folder with a `.lco` file is treated as a letter

## Directory

- [`templates/workbench/`](../workbench.md)
