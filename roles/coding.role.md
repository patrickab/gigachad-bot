---
# Interactive Pi threads (the Pi tab) on pi-bare: the base role every other role here includes. It holds only what is
# gigachad's own: defaults, Pi's built-in tools, gigachad's tool server, the extensions in this repository and the one
# user extension every thread needs (pi-context-prune, with its settings). The owner's home files, skills, user extensions and agent-dir items, and the workspace's AGENTS.md, come from the global
# place file (`~/.config/agents/place.md`), the repository's AGENTS.md from its project place file (`.agents/place.md`).
# The body stays empty: no prompt of gigachad's own. Relative paths resolve against this folder, `~` to home.
name: coding
# Every coding thread in a factory-registered repository works in its own factory workspace (worktree + preview).
worktree: true
defaults:
  harness: pi-bare
  model: anthropic/claude-opus-5-5
  thinking: medium
# How to write a plugin for the project; the plugin tools under `serverTools` are granted only in a project that has one.
skills: [../skills/gigachad-plugin]
# Pi's default tools; a bare launch with extensions keeps only the built-ins listed here.
tools: [read, bash, edit, write]
# gigachad's tool server (genai-host `src/tools/`), the thread's own browser and the host's user memory among its tools.
serverTools:
  gigachad: [terminal, web_search, web_fetch, intercom, request_secret, list_secrets, browser, show_widget, show_preview, plugin_list, plugin_call, review_fix_merge, merge_now, hold_merge, resume_merge, request_worktree, memory_tree, memory_read, memory_remember, memory_edit]
harness:
  pi-bare:
    # Pi's codemode tool: scripts batch tool calls so only what they return reaches the context. Only the Pi engine honours it.
    codemode: true
    # gigachad's own Pi extensions; they load after the global file's user extensions (places merge lowest first).
    extensions:
      - ../genai-host/extensions/gateway-provider.ts
      # The user memory prompt block; the roles including coding hide it with the memory tools.
      - ../genai-host/extensions/user-memory.ts
      - ../pi-extensions/files.ts
      # Fold and prune: every gigachad thread needs it, so it does not hang on the global place file (which lists it
      # too; a repeated item keeps the global file's position). Its settings are copied, since it refuses symlinks.
      - ~/.pi/agent/git/github.com/patrickab/pi-context-prune/index.ts
    agentDirCopies:
      - context-prune
---
