# `roles/workbench-notebook.role.md`

Role of the chat beside a notebook: a coding thread with the notebook instructions added.
Entry: Role `workbench-notebook`

Consumes:
- The `coding` role, which it includes
- The prompt `templates/workbench/notebook.md`, added as a context file after Pi's system prompt

Provides:
- Setup of threads of workbench chat kind `notebook`

Invariants:
- The body stays empty: instructions belong in the prompt template

Facts:
- Runs in the main checkout, not in a workspace
- Hides the user memory and the review and merge tools of the coding role

## Directory

- [`roles/`](../roles.md)
