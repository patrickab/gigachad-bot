# `roles/coding.role.md`

Base role of gigachad's interactive agent threads: default model, tools, skills and Pi extensions.
Entry: Role `coding`, for threads in the Pi tab

A role file tells harness-bridge, which launches agents, how to set up a thread. This one serves the Pi tab's coding threads; the other roles in the folder include it and change only what differs.

Consumes:
- The global place file (`~/.config/agents/place.md`) and the project's (`.agents/place.md`), which add home files, skills, user extensions and AGENTS.md
- pi-context-prune installed under `~/.pi/agent/git`, and its settings in the agent directory

Provides:
- Threads on the `pi-bare` harness that work in their own factory workspace when the repository is registered with the factory
- gigachad's own tools for the agent, among them the terminal, web, browser, secrets, widgets, previews, user memory and the review and merge of its workspace

Invariants:
- The body stays empty: the role file adds no prompt text itself; the user memory block comes from an extension it lists
- A bare launch with extensions keeps only the built-in tools listed here

Facts:
- A tool or extension added here reaches every including role unless that role hides it
- User memory is meant for this role alone: the including roles hide the memory tools and the memory prompt block
- The plugin tools listed here are granted only in a project that has a plugin
- pi-context-prune is listed although the global place file has it too, so that no thread depends on that file
- The settings of pi-context-prune are copied because it refuses symlinks
- Codemode, Pi's tool for batching tool calls in a script, is honoured only by the Pi engine
- Relative paths resolve against the `roles/` folder

## Directory

- [`roles/`](../roles.md)
