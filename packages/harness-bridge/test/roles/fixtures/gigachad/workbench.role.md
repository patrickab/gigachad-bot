---
name: workbench
tools: [read, web_fetch, web_search]
mcpServers:
  - name: documents
    command: bun
    args: [run, mcp/documents.ts]
    env:
      DOCUMENTS_ROOT: /srv/documents
defaults:
  harness: pi
  model: claude-sonnet
harness:
  pi:
    extensions: [workbench-tools]
    slice: workbench.slice
---
You are the workbench assistant of gigachad: answer the user's questions about their documents.
