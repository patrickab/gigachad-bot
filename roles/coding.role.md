---
# Interactive Pi threads (the Pi tab) on pi-bare: the setup pi-host's local `coding` children load, no t3 prompt or
# tools. The body stays empty: no prompt of gigachad's own. Relative paths resolve against this folder, `~` to home.
# pi-host appends the workspace's AGENTS.md per session.
name: coding
defaults:
  harness: pi-bare
  model: anthropic/claude-opus-5-5
  thinking: medium
# Pi's default tools; a bare launch with extensions keeps only the built-ins listed here.
tools: [read, bash, edit, write]
skills:
  - ~/.pi/agent/skills
contextFiles:
  - role:~/.pi/agent/AGENTS.md
harness:
  pi-bare:
    # The user's enabled user-scope extensions and packages in Pi's load order, minus pi-extensions/exclude.json,
    # pi-host's own session-holder and Pi's built-ins (`builtin:*` is no path the fork accepts).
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
      - ~/.pi/agent/extensions/intercom-gate.ts
      - ~/.pi/agent/extensions/agent-proc.ts
      - ~/.pi/agent/npm/node_modules/pi-intercom/index.ts
      - ~/.pi/agent/npm/node_modules/pi-agent-browser-native/dist/extensions/agent-browser/index.js
      - ~/.pi/agent/npm/node_modules/pi-web-access/dist/index.js
      - ~/.pi/agent/npm/node_modules/pi-rtk-optimizer/index.ts
      # fold and prune
      - ~/.pi/agent/git/github.com/patrickab/pi-context-prune/index.ts
      - ~/.pi/agent/factory/releases/current/src/pi/index.ts
      - ~/.pi/agent/npm/node_modules/pi-vibe-attribution/extensions/vibe-attribution.ts
---
