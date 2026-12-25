---
# The factory's task agent on an engine thread, coder and documenter alike (src/task/runner.ts). The factory passes model
# and thinking per run (its decision gates); defaults.model only satisfies the role file format. Its system prompt is the
# factory's composed one (src/agents/thread-agent.ts), so the file has no text. No handoff: a round ends with the agent's text.
name: coder
defaults: { harness: pi-bare, model: set-per-run }
tools: [read, write, edit, bash, grep, find, ls]
serverTools:
  factory: [factory, feedback, map_read, map_write, factory_ask_supervisor, factory_note, app, browser]
---
