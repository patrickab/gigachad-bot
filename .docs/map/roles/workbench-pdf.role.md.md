# `roles/workbench-pdf.role.md`

Role of the chat beside a PDF document: the setup every thread gets, with the PDF instructions added.
Entry: Role `workbench-pdf`

Consumes:
- The base role `thread`, which it includes
- The prompt `templates/workbench/pdf.md`, added as a context file after Pi's system prompt

Provides:
- Setup of threads of workbench chat kind `pdf`

Invariants:
- The body stays empty: instructions belong in the prompt template

Facts:
- Runs in the workbench's folder for PDF chats, not in a workspace
- Has neither the user memory nor the review and merge tools: only the coding role adds them

## Directory

- [`roles/`](../roles.md)
