# `roles/workbench-pdf.role.md`

Role of the chat beside a PDF document: a coding thread with the PDF instructions added.
Entry: Role `workbench-pdf`

Consumes:
- The `coding` role, which it includes
- The prompt `templates/workbench/pdf.md`, added as a context file after Pi's system prompt

Provides:
- Setup of threads of workbench chat kind `pdf`

Invariants:
- The body stays empty: instructions belong in the prompt template

Facts:
- Runs in the workbench's folder for PDF chats, not in a workspace
- Hides the user memory and the review and merge tools of the coding role

## Directory

- [`roles/`](../roles.md)
