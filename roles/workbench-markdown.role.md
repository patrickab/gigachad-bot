---
# The chat of a Markdown file (workbench chat kind `markdown`) on pi-bare: role coding's setup (defaults, tools, skills,
# context files, server tools, MCP servers, extensions; this file mirrors coding.role.md) plus the kind's prompt, appended to Pi's default system
# prompt as a context file. The body stays empty. Relative paths resolve against this folder, `~` to home.
name: workbench-markdown
defaults:
  harness: pi-bare
  model: anthropic/claude-opus-5-5
  thinking: medium
# Pi's default tools; a bare launch with extensions keeps only the built-ins listed here.
tools: [read, bash, edit, write]
# gigachad's tool server (pi-host `src/tools/`) and the thread's own server browser (reserved entry of the fork).
serverTools:
  gigachad: [terminal, web_search, web_fetch, intercom, request_secret, list_secrets]
mcpServers:
  - name: browser
    url: t3://browser
skills:
  - ~/.pi/agent/skills
contextFiles:
  - role:~/.pi/agent/AGENTS.md
  - role:../templates/workbench/markdown.md
harness:
  pi-bare:
    # The user's enabled user-scope extensions and packages in Pi's load order, minus the UI-only ones
    # (chips, minimal-ui, models-picker, omp-ui) and Pi's built-ins (`builtin:*` is no path the fork accepts).
    # Mirrors coding.role.md: the role format has no include, roles.test.ts keeps the copies equal.
    extensions:
      - ../pi-host/extensions/gateway-provider.ts
      - ../pi-extensions/files.ts
      - ~/.pi/agent/extensions/video-paste.ts
      - ~/.pi/agent/extensions/worktree.ts
      - ~/.pi/agent/extensions/btw/index.ts
      - ~/.pi/agent/extensions/mistral-vibe.ts
      - ~/.pi/agent/extensions/context-usage/index.ts
      - ~/.pi/agent/extensions/session-titles.ts
      - ~/.pi/agent/extensions/sessions-picker.ts
      - ~/.pi/agent/extensions/markdown-copy.ts
      - ~/.pi/agent/npm/node_modules/pi-rtk-optimizer/index.ts
      # fold and prune
      - ~/.pi/agent/git/github.com/patrickab/pi-context-prune/index.ts
      - ~/.pi/agent/factory/releases/current/src/pi/index.ts
      - ~/.pi/agent/npm/node_modules/pi-vibe-attribution/extensions/vibe-attribution.ts
---
