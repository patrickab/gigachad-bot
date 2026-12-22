---
name: coding
tools: [read, write, edit, bash]
contextFiles:
  - role:context/shared.md
  - workspace:AGENTS.md
defaults:
  harness: pi-bare
  model: claude-opus
harness:
  pi-bare:
    contextFiles:
      - role:context/pi.md
      - workspace:PI.md
    extensions: [/opt/pi/extensions/workbench.ts]
    agentDirEntries: [prompts, themes/dark.json]
    settingsKeys: [theme, compaction]
  claude-bare:
    contextFiles:
      - role:context/claude.md
      - workspace:CLAUDE.md
---
You are gigachad's coding assistant.
