# `.agents/place.md`

Sets what every agent thread in this repository gets, whatever its role: AGENTS.md and two analysis skills.

A place file is how a folder adds its own setup to the agents that work there. This one gives all of them the repository's rules, and the ways to measure the app's performance and to find what the agent factory wastes.

Consumes:
- AGENTS.md at the repository root
- The skills skills/analyze-performance and skills/analyze-factory

Provides:
- The project-wide part of an agent thread's configuration

Facts:
- It is read as committed on the default branch: an edit in a worktree changes nothing until it is merged
- Paths in it resolve against the .agents folder, not the repository root
- A skill costs one line in the prompt and is read when needed

## Directory

- [`.agents/`](../.agents.md)
