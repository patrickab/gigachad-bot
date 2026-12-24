# `roles/workbench-canvas.role.md`

Role of the chat beside a canvas: a coding thread with the canvas instructions added.
Entry: Role `workbench-canvas`

Consumes:
- The `coding` role, which it includes
- The prompt `templates/workbench/canvas.md`, added as a context file after Pi's system prompt

Provides:
- Setup of threads of workbench chat kind `canvas`

Invariants:
- The body stays empty: instructions belong in the prompt template

Facts:
- Runs in the workbench's folder for canvas chats, not in a workspace
- Hides the user memory and the review and merge tools of the coding role

## Directory

- [`roles/`](../roles.md)
