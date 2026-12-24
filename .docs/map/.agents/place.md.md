# `.agents/place.md`

Sets what every agent thread working in this repository gets as context, whatever its role: AGENTS.md.

A place file is harness-bridge's way for a folder to add its own setup to the agents that work there. This one makes sure the repository's rules reach all of them.

Consumes:
- AGENTS.md at the repository root

Provides:
- The project-wide part of an agent thread's configuration

Facts:
- It is read as committed on the default branch: an edit in a worktree changes nothing until it is merged
- Paths in it resolve against the .agents folder, not the repository root

## Directory

- [`.agents/`](../.agents.md)
