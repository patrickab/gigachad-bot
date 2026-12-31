# `roles`

Defines the kinds of agent threads the app can start, each with its model, tools, skills and instructions.

A thread is one agent conversation, and it starts with one role from here: coding, supervising the agent factory, or helping beside an open document. harness-bridge, the package that launches agents, reads the role and combines it with the user's global setup and the setup of the repository the thread works in.

The role `thread` is the base: every other role includes it and adds only its own, and no thread starts with it. It holds the shared model, tools, skill and extensions. The coding role adds the user's long-term memory, the tool to report a problem noticed in the repository, the tools to review and merge a workspace and, in repositories registered with the factory, such a workspace of its own. The supervisor role adds the factory's tools and hides the factory's Pi extension from the user's global setup, so these tools come only from the tool server. The document roles add the instructions for their document type from `templates/workbench`. Supervisor and document threads get no workspace of their own.

## Boundaries

- Role files carry no prompt text: instructions for document chats belong in templates/workbench

## Where to change

- Give every agent thread a new tool, skill or Pi extension, or change the default model: `roles/thread.role.md`
- Give only coding threads a new tool or Pi extension: `roles/coding.role.md`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`coding.role.md`](roles/coding.role.md.md)                         | Role of the Pi tab's coding threads: adds an own workspace with review and merge tools, user memory and notes. |
| [`subagent.role.md`](roles/subagent.role.md.md)                     | ? |
| [`supervisor.role.md`](roles/supervisor.role.md.md)                 | Role of threads that drive agent-factory tasks: the base setup plus the factory, brainstorm and message tools. |
| [`thread.role.md`](roles/thread.role.md.md)                         | Base role the other roles include: the model, tools, skill and extensions that interactive agent threads get. |
| [`workbench-canvas.role.md`](roles/workbench-canvas.role.md.md)     | Role of the chat beside a canvas: the setup every thread gets, with the canvas instructions added. |
| [`workbench-latex.role.md`](roles/workbench-latex.role.md.md)       | Role of the chat beside a LaTeX project: the base setup with the LaTeX writing guide and prompt added. |
| [`workbench-markdown.role.md`](roles/workbench-markdown.role.md.md) | Role of the chat beside a Markdown file: the setup every thread gets, with the Markdown instructions added. |
| [`workbench-notebook.role.md`](roles/workbench-notebook.role.md.md) | Role of the chat beside a notebook: the setup every thread gets, with the notebook instructions added. |
| [`workbench-pdf.role.md`](roles/workbench-pdf.role.md.md)           | Role of the chat beside a PDF document: the setup every thread gets, with the PDF instructions added. |

## Entry points

- [`roles/coding.role.md`](roles/coding.role.md.md) — Role `coding`, the default for threads in the Pi tab
- [`roles/supervisor.role.md`](roles/supervisor.role.md.md) — Role `supervisor`, for threads that drive factory tasks
- [`roles/workbench-canvas.role.md`](roles/workbench-canvas.role.md.md) — Role `workbench-canvas`
- [`roles/workbench-latex.role.md`](roles/workbench-latex.role.md.md) — Role `workbench-latex`, the chat of a LaTeX project
- [`roles/workbench-markdown.role.md`](roles/workbench-markdown.role.md.md) — Role `workbench-markdown`
- [`roles/workbench-notebook.role.md`](roles/workbench-notebook.role.md.md) — Role `workbench-notebook`
- [`roles/workbench-pdf.role.md`](roles/workbench-pdf.role.md.md) — Role `workbench-pdf`
