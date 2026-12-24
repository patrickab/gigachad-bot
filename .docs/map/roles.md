# `roles`

Agent role files: templates over harness-bridge's places giving each thread role its gigachad-specific setup.

A thread picks one role here; harness-bridge's place resolver layers it between the owner's global place file (~/.config/agents/place.md: home instruction files, skills, user Pi extensions, agent-dir items, the workspace's AGENTS.md) and a repository's project place file (.agents/place.md). coding is the base: defaults, built-in tools, gigachad's tool server and the Pi extensions of this repository; it alone remembers (user memory tools and prompt extension). supervisor and the workbench-<kind> roles include coding and state only their differences through hide and their own lists: the workbench roles add their kind's prompt, supervisor adds the factory MCP tools and hides agent-factory's Pi extension so its factory tools come only over MCP.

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
