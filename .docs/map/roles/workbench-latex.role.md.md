# `roles/workbench-latex.role.md`

Role of the chat beside a LaTeX project: the setup every thread gets, with the LaTeX instructions added.
Entry: Role `workbench-latex`

Consumes:
- The base role `thread`, which it includes
- The prompt `templates/workbench/latex.md`, added as a context file after Pi's system prompt

Provides:
- Setup of threads of workbench chat kind `latex`

Invariants:
- The body stays empty: instructions belong in the prompt template

Facts:
- Runs in the folder of the LaTeX project, not in a workspace
- Has neither the user memory nor the review and merge tools: only the coding role adds them

## Directory

- [`roles/`](../roles.md)
