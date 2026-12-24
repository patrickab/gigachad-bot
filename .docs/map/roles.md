# `roles`

Defines the kinds of agent threads the app can start, each with its model, tools, skills and instructions.

A thread is one agent conversation, and it starts with one role from here: coding, supervising the agent factory, or helping beside an open document. harness-bridge, the package that launches agents, reads the role and combines it with the user's global setup and the setup of the repository the thread works in.

The coding role is the base, and every other role includes it and states only what differs. The document roles add the instructions for their document type from `templates/workbench`, and the supervisor role adds the factory's tools. All of them hide the user's long-term memory and the review and merge tools, and they work in the main checkout, while a coding thread gets its own workspace in repositories registered with the factory.

## Boundaries

- Role files carry no prompt text: instructions for document chats belong in templates/workbench

## Where to change

- Give every agent thread a new tool, skill or Pi extension (other roles inherit it unless they hide it): `roles/coding.role.md`
- Change the default model of agent threads: `roles/coding.role.md`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`coding.role.md`](roles/coding.role.md.md)                         | Base role of gigachad's interactive agent threads: default model, tools, skills and Pi extensions. |
| [`supervisor.role.md`](roles/supervisor.role.md.md)                 | Role of threads that drive agent-factory tasks: a coding thread with the factory and brainstorm tools. |
| [`workbench-canvas.role.md`](roles/workbench-canvas.role.md.md)     | Role of the chat beside a canvas: a coding thread with the canvas instructions added. |
| [`workbench-latex.role.md`](roles/workbench-latex.role.md.md)       | Role of the chat beside a LaTeX project: a coding thread with the LaTeX instructions added. |
| [`workbench-markdown.role.md`](roles/workbench-markdown.role.md.md) | Role of the chat beside a Markdown file: a coding thread with the Markdown instructions added. |
| [`workbench-notebook.role.md`](roles/workbench-notebook.role.md.md) | Role of the chat beside a notebook: a coding thread with the notebook instructions added. |
| [`workbench-pdf.role.md`](roles/workbench-pdf.role.md.md)           | Role of the chat beside a PDF document: a coding thread with the PDF instructions added. |

## Entry points

- [`roles/coding.role.md`](roles/coding.role.md.md) — Role `coding`, the default for threads in the Pi tab
- [`roles/supervisor.role.md`](roles/supervisor.role.md.md) — Role `supervisor`
- [`roles/workbench-canvas.role.md`](roles/workbench-canvas.role.md.md) — Role `workbench-canvas`
- [`roles/workbench-latex.role.md`](roles/workbench-latex.role.md.md) — Role `workbench-latex`
- [`roles/workbench-markdown.role.md`](roles/workbench-markdown.role.md.md) — Role `workbench-markdown`
- [`roles/workbench-notebook.role.md`](roles/workbench-notebook.role.md.md) — Role `workbench-notebook`
- [`roles/workbench-pdf.role.md`](roles/workbench-pdf.role.md.md) — Role `workbench-pdf`
