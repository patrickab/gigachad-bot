# `roles/workbench-latex.role.md`

Role of the chat beside a LaTeX project: a coding thread with the LaTeX instructions added.
Entry: Role `workbench-latex`

Consumes:
- The `coding` role, which it includes
- The prompt `templates/workbench/latex.md`, added as a context file after Pi's system prompt

Provides:
- Setup of threads of workbench chat kind `latex`

Invariants:
- The body stays empty: instructions belong in the prompt template

Facts:
- Runs in the folder of the LaTeX project, not in a workspace
- Hides the user memory and the review and merge tools of the coding role

## Directory

- [`roles/`](../roles.md)
