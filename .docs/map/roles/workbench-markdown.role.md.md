# `roles/workbench-markdown.role.md`

Role of the chat beside a Markdown file: the setup every thread gets, with the Markdown instructions added.
Entry: Role `workbench-markdown`

Consumes:
- The base role `thread`, which it includes
- The prompt `templates/workbench/markdown.md`, added as a context file after Pi's system prompt

Provides:
- Setup of threads of workbench chat kind `markdown`

Invariants:
- The body stays empty: instructions belong in the prompt template

Facts:
- Runs in the workbench's folder for Markdown documents, not in a workspace
- Has neither the user memory nor the review and merge tools: only the coding role adds them

## Directory

- [`roles/`](../roles.md)
