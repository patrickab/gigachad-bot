# `roles/workbench-markdown.role.md`

Role of the chat beside a Markdown file: a coding thread with the Markdown instructions added.
Entry: Role `workbench-markdown`

Consumes:
- The `coding` role, which it includes
- The prompt `templates/workbench/markdown.md`, added as a context file after Pi's system prompt

Provides:
- Setup of threads of workbench chat kind `markdown`

Invariants:
- The body stays empty: instructions belong in the prompt template

Facts:
- Runs in the workbench's folder for Markdown documents, not in a workspace
- Hides the user memory and the review and merge tools of the coding role

## Directory

- [`roles/`](../roles.md)
