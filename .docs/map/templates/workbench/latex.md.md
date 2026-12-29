# `templates/workbench/latex.md`

Instructions for the agent beside a LaTeX project on what the workbench sends, shows and builds.

The user edits in Neovim and sees the compiled PDF beside the chat while the agent works on the same files. This adds only what the workbench does to the general LaTeX writing guide in the agent's context.

Consumes:
- The "Writing LaTeX" guide in the agent's context
- A first message naming the project folder, its root file when known and the folder of the template sets
- The `STYLE.md` and `template.toml` of the template sets

Provides:
- How to read a selection, follow a change of root file, switch a deck's theme and write in a letter folder

Invariants:
- The formats of the first message and of a selection (`file:start-end` with quoted lines) must match what the app sends
- The agent never runs LaTeX tools: the PDF rebuilds on every change

Facts:
- A switched theme stays buildable only because the agent resolves every `\question` and `\visual` as told here
- Switching copies the new set's files without overwriting an existing one unless the user agrees
- A folder with a `.lco` file is a letter: design and sender sit in their own `.lco` files, the root holds the letter's text

## Directory

- [`templates/workbench/`](../workbench.md)
