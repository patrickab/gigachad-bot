# `templates/workbench/notebook.md`

Instructions for the agent that edits a Jupyter notebook while the user runs it in the browser.

Consumes:
- A first message `File: <path>` and selections as `file:start-end` with quoted lines

Provides:
- The prompt of the workbench role for notebooks

Invariants:
- The agent runs in the folder where the notebook's kernel runs, so that relative paths in its code mean the same for both
- Only a cell's source is edited in the notebook's JSON; outputs and every other field stay as they are

Facts:
- The prompt forbids the agent to run code, though its role has a shell: the user runs the cells in the browser

## Directory

- [`templates/workbench/`](../workbench.md)
