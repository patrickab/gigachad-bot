---
# Interactive Pi threads (the Pi tab) on pi-bare: the setup pi-host's local `coding` children load, no t3 prompt or
# tools. The body stays empty: no prompt of gigachad's own. Relative paths resolve against this folder, `~` to home.
# Each harness gets its own global instruction file (harness.<id>.contextFiles); pi-host appends the workspace's
# AGENTS.md after them on every harness.
name: coding
defaults:
  harness: pi-bare
  model: anthropic/claude-opus-5-5
  thinking: medium
# Pi's default tools; a bare launch with extensions keeps only the built-ins listed here.
tools: [read, bash, edit, write]
# gigachad's tool server (pi-host `src/tools/`), the thread's own browser and the host's user memory among its tools.
serverTools:
  gigachad: [terminal, web_search, web_fetch, intercom, request_secret, list_secrets, browser, memory_tree, memory_read, memory_remember, memory_edit]
skills:
  - ~/.pi/agent/skills
harness:
  claude-bare:
    contextFiles:
      - role:~/.claude/CLAUDE.md
  pi-bare:
    contextFiles:
      - role:~/.pi/agent/AGENTS.md
    # The user's enabled user-scope extensions and packages in Pi's load order, minus the UI-only ones
    # (chips, minimal-ui, models-picker, omp-ui) and Pi's built-ins (`builtin:*` is no path the fork accepts).
    extensions:
      - ../pi-host/extensions/gateway-provider.ts
      # The user memory prompt block; only in coding, the one role with the memory tools.
      - ../pi-host/extensions/user-memory.ts
      - ../pi-extensions/files.ts
      - ~/.pi/agent/extensions/video-paste.ts
      - ~/.pi/agent/extensions/worktree.ts
      - ~/.pi/agent/extensions/btw/index.ts
      - ~/.pi/agent/extensions/mistral-vibe.ts
      - ~/.pi/agent/extensions/context-usage/index.ts
      - ~/.pi/agent/extensions/session-titles.ts
      # sessions-picker left out: a full-screen terminal picker (`ctx.ui.custom`), nothing in an RPC thread
      # markdown-copy left out: wraps pi-tui's terminal clipboard copy of a TUI selection, which an RPC thread has not
      - ~/.pi/agent/npm/node_modules/pi-rtk-optimizer/index.ts
      # fold and prune
      - ~/.pi/agent/git/github.com/patrickab/pi-context-prune/index.ts
      - ~/.pi/agent/factory/releases/current/src/pi/index.ts
      - ~/.pi/agent/npm/node_modules/pi-vibe-attribution/extensions/vibe-attribution.ts
    # What the extensions above read from the agent dir (the thread has its own). Copied at each thread start, since
    # pi-context-prune refuses symlinked settings: pi-context-prune its settings, context-usage its learned
    # chars-per-token store, pi-rtk-optimizer its config. The thread's writes to the copies stay in the thread.
    agentDirCopies:
      - context-prune
      - context-usage-ratios.json
      - extensions/pi-rtk-optimizer
    # Linked: the factory extension's home, shared with the user's Pi.
    agentDirEntries:
      - factory
    # session-titles names the session with the tiny model.
    settingsKeys: [tinyModel]
---
