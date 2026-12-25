# `roles/workbench-canvas.role.md`

Role of the chat beside a canvas: the setup every thread gets, with the canvas instructions added.
Entry: Role `workbench-canvas`

Consumes:
- The base role `thread`, which it includes
- The prompt `templates/workbench/canvas.md`, added as a context file after Pi's system prompt

Provides:
- Setup of threads of workbench chat kind `canvas`

Invariants:
- The body stays empty: instructions belong in the prompt template

Facts:
- Runs in the workbench's folder for canvas chats, not in a workspace
- Has neither the user memory nor the review and merge tools: only the coding role adds them

## Directory

- [`roles/`](../roles.md)
