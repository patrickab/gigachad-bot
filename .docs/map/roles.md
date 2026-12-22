# `roles`

Agent role files: templates over harness-bridge's places giving each thread role its gigachad-specific setup.

A thread picks one role here; harness-bridge's place resolver layers it between the owner's global place file (~/.config/agents/place.md: home instruction files, skills, user Pi extensions, agent-dir items, the workspace's AGENTS.md) and a repository's project place file (.agents/place.md). coding is the base: defaults, built-in tools, gigachad's tool server and the Pi extensions of this repository; it alone remembers (user memory tools and prompt extension). supervisor and the workbench-<kind> roles include coding and state only their differences through hide and their own lists: the workbench roles add their kind's prompt, supervisor adds the factory MCP tools and hides agent-factory's Pi extension so its factory tools come only over MCP.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`coding.role.md`](roles/coding.role.md.md)                         | Base role of agent threads: gigachad's defaults, built-in tools, tool server and repository Pi extensions. |
| [`supervisor.role.md`](roles/supervisor.role.md.md)                 | Role of supervisor threads: includes coding, adds agent-factory's MCP tools, hides memory and the factory Pi extension. |
| [`workbench-canvas.role.md`](roles/workbench-canvas.role.md.md)     | Role of the canvas workbench chat: includes coding, adds the kind's prompt as a context file, hides user memory. |
| [`workbench-latex.role.md`](roles/workbench-latex.role.md.md)       | Role of the latex workbench chat: includes coding, adds the kind's prompt as a context file, hides user memory. |
| [`workbench-markdown.role.md`](roles/workbench-markdown.role.md.md) | Role of the markdown workbench chat: includes coding, adds the kind's prompt as a context file, hides user memory. |
| [`workbench-notebook.role.md`](roles/workbench-notebook.role.md.md) | Role of the notebook workbench chat: includes coding, adds the kind's prompt as a context file, hides user memory. |
| [`workbench-pdf.role.md`](roles/workbench-pdf.role.md.md)           | Role of the pdf workbench chat: includes coding, adds the kind's prompt as a context file, hides user memory. |
