# `roles`

Agent role files: each thread's default harness, model, tools, extensions and context, read by pi-host's engine bridge.

The workbench roles copy the coding role and add their kind's prompt, since the role format has no include; pi-host/test/roles.test.ts keeps the copies equal. Only coding remembers: it alone lists the user memory tools (memory_tree, memory_read, memory_remember, memory_edit) and pi-host's user memory prompt extension; every role that copies coding leaves both out. The supervisor role also copies coding, adds the factory MCP tools (serverTools.factory) and drops agent-factory's Pi extension, so its factory tools come only over MCP.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`coding.role.md`](roles/coding.role.md.md)                         | ? |
| [`supervisor.role.md`](roles/supervisor.role.md.md)                 | ? |
| [`workbench-canvas.role.md`](roles/workbench-canvas.role.md.md)     | ? |
| [`workbench-latex.role.md`](roles/workbench-latex.role.md.md)       | ? |
| [`workbench-markdown.role.md`](roles/workbench-markdown.role.md.md) | ? |
| [`workbench-notebook.role.md`](roles/workbench-notebook.role.md.md) | ? |
| [`workbench-pdf.role.md`](roles/workbench-pdf.role.md.md)           | ? |
