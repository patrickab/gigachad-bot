# `roles/coding.role.md`

Base role of gigachad's interactive agent threads: default model, tools, skills and Pi extensions.
Entry: Role `coding`, the default for threads in the Pi tab

A role file tells harness-bridge, which launches agents, how to set up a thread. This one serves the Pi tab's coding threads, and every other role in the folder includes it and changes only what differs.

Consumes:
- The global place file (`~/.config/agents/place.md`) and the project's, which add home files, skills and AGENTS.md
- pi-context-prune installed under `~/.pi/agent/git`

Provides:
- Threads on the `pi-bare` harness that work in their own factory workspace when the repository is registered with the factory

Invariants:
- The body stays empty: gigachad adds no prompt of its own
- A bare launch with extensions keeps only the built-in tools listed here

Facts:
- A tool or extension added here reaches every including role unless that role hides it
- Only this role remembers: the including roles hide the user memory tools and prompt block
- The plugin tools listed here are granted only in a project that has a plugin
- Relative paths resolve against the `roles/` folder

## Directory

- [`roles/`](../roles.md)
