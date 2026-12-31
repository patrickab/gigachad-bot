---
# The base role: what every interactive Pi thread (the Pi tab, on pi-bare) gets. Every other role here includes it and adds
# only its own, so a tool listed here reaches all of them. No thread starts with it: nobody picks it and nothing lists it.
# It holds only what is gigachad's own: defaults, Pi's built-in tools, gigachad's tool server, the extensions in this
# repository and the one user extension every thread needs (pi-context-prune, with its settings). The owner's home files,
# skills, user extensions and agent-dir items, and the workspace's AGENTS.md, come from the global place file
# (`~/.config/agents/place.md`), the repository's AGENTS.md from its project place file (`.agents/place.md`).
# The body stays empty: gigachad's own prompt is the context file below, after Pi's default system prompt. Relative paths resolve against this folder, `~` to home.
name: thread
# Runs in the main checkout, not in a workspace.
worktree: false
defaults:
  harness: pi-bare
  model: anthropic/claude-opus-5-5
  thinking: medium
# How to write a plugin for the project; the plugin tools under `serverTools` are granted only in a project that has one.
skills: [../skills/gigachad-plugin]
# Pi's default tools; a bare launch with extensions keeps only the built-ins listed here.
tools: [read, bash, edit, write]
# What gigachad's chat draws from a reply, and how its briefing shortens one. A terminal has neither, so they
# are not in the owner's global prompts.
contextFiles:
  - role:../templates/thread/diagrams.md
  - role:../templates/thread/session-log.md
# gigachad's tool server (genai-host `src/tools/`), the thread's own browser among its tools.
serverTools:
  gigachad: [terminal, web_search, web_fetch, intercom, spawn_subagent, request_secret, list_secrets, use_passkey, create_passkey, browser, show_widget, show_preview, show_plot, session_log, plugin_list, plugin_call, request_gpu_runner, request_cpu_runner, request_ci_runner, schedule_task, list_scheduled_tasks, delete_scheduled_task]
harness:
  pi-bare:
    # Pi's codemode tool: scripts batch tool calls so only what they return reaches the context. Only the Pi engine honours it.
    codemode: true
    # gigachad's own Pi extensions; they load after the global file's user extensions (places merge lowest first).
    extensions:
      - ../genai-host/extensions/gateway-provider.ts
      - ../pi-extensions/files.ts
      # Fold and prune: every gigachad thread needs it, so it does not hang on the global place file (which lists it
      # too; a repeated item keeps the global file's position). Its settings are copied, since it refuses symlinks.
      - ~/.pi/agent/git/github.com/patrickab/pi-context-prune/index.ts
      # Last: it undoes what the user's Vibe extension marks
      - ../packages/completion-bridge/src/pi/apiCreditsExtension.ts
    agentDirCopies:
      - context-prune
---
