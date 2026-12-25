# `roles/workbench-notebook.role.md`

Role of the chat beside a notebook: the setup every thread gets, with the notebook instructions added.
Entry: Role `workbench-notebook`

Consumes:
- The base role `thread`, which it includes
- The prompt `templates/workbench/notebook.md`, added as a context file after Pi's system prompt

Provides:
- Setup of threads of workbench chat kind `notebook`

Invariants:
- The body stays empty: instructions belong in the prompt template

Facts:
- Runs in the mounted folder that holds the notebook, else in the notebook's own folder, not in a workspace
- Has neither the user memory nor the review and merge tools: only the coding role adds them

## Directory

- [`roles/`](../roles.md)
